#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare direct mel residuals with continuous and discrete acoustic representations."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.acoustic_data import WORK, split
from experiments.neural.flow_trials import scores
from training.corpus.clause_batches import Batches
from inference.models.reading_codec import Acoustic, nearest, lookup


def indices(groups):
    for width, spans in sorted(groups.items()):
        t = torch.arange(width, device="cuda")
        for batch in spans.cuda().split(max(1, 12288//width)):
            start, length = batch.unbind(1)
            yield (start[:, None]+t).masked_fill(t >= length[:, None], -1)


@torch.no_grad()
def dictionary(data, groups):
    torch.manual_seed(717)
    ids = torch.cat([i[i >= 0] for i in indices(groups)])
    ids = ids[torch.randperm(len(ids), device="cuda")[:262144]]
    y = data[2][ids].float()
    error = (y-data[1][ids].float())[y.amax(-1) > -4.5]
    # Preserve the zero residual exactly in the continuous representation.
    basis = torch.linalg.eigh(error.T @ error)[1][:, -16:].T.contiguous()
    z = error @ basis.T
    blocks = z.view(-1, 4, 4).transpose(1, 2)
    centres = blocks[:64].transpose(0, 1).contiguous()
    for _ in range(24):
        ids = nearest(z, centres)
        weight = F.one_hot(ids, 64).float()
        sums = torch.einsum("ngk,ngd->gkd", weight, blocks)
        count = weight.sum(0).unsqueeze(-1)
        centres = torch.where(count > 0, sums/count.clamp_min(1), centres)
    print("dictionary", len(z), "min population", int(count.min()), flush=True)
    return basis, centres


@torch.no_grad()
def assess(data, samples, net, oracle=False):
    values = []
    for ids in samples:
        h, x, y = (a[ids].float() for a in data)
        valid = ids >= 0
        active = valid & (y.amax(-1) > -4.5)
        if oracle:
            z = (y-x) @ net.basis.T
            compressed = lookup(nearest(z, net.centres), net.centres)
            outputs = [x, x+z @ net.basis, x+compressed @ net.basis]
        else:
            raw = net.predict(h, valid)
            outputs = [x+net.decode(raw)]
            if net.mode == "codes":
                outputs.append(x+net.decode(raw, hard=True))
        values.append(torch.stack([scores(out, y, active) for out in outputs], 1))
    return torch.cat(values).mean(0).cpu().numpy()


def fit(data, groups, samples, basis, centres, args, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Acoustic(data[0].size(1), mode, args.width).cuda()
    net.basis.copy_(basis)
    net.centres.copy_(centres)
    opt = torch.optim.AdamW(net.parameters(), lr=.0007, fused=True)
    train = Batches({w: g.tolist() for w, g in groups.items()}, "cuda")
    if mode == "codes":
        labels = torch.cat([nearest((y.float()-x.float()) @ basis.T, centres)
                            for x, y in zip(data[1].split(65536), data[2].split(65536))])
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    best = float("inf")
    for step in range(1, args.steps+1):
        net.train()
        ids = train.sample(6144, rng)
        valid = ids >= 0
        h, x, y = (a[ids].float() for a in data)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = net.predict(h, valid)
        pred = x+net.decode(raw)
        err = pred-y
        weight = valid*(.25+.75*(y.amax(-1) > -4.5))
        cost = err.abs().mean(-1)
        if mode == "codes":
            ce = F.cross_entropy(raw.reshape(-1, 64), labels[ids].flatten(), reduction="none")
            cost = cost+.1*ce.view(*ids.shape, 4).mean(-1)
        loss = (cost*weight).sum()/weight.sum()
        edge = valid[:, 1:] & valid[:, :-1]
        loss += .2*(err.diff(dim=1).abs().mean(-1)*edge).sum()/edge.sum().clamp_min(1)
        if args.anchor:
            loss += args.anchor*((pred-x).square().mean(-1)*weight).sum()/weight.sum()
        if args.motion:
            active = valid & (y.amax(-1) > -4.5)
            loss += args.motion*scores(pred, y, active)[:, 1].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if step in (25, 100, 300, 600, 1200, args.steps):
            result = assess(data, samples, net.eval())
            print(mode, seed, step, result.round(5).tolist(), flush=True)
            score = result[0] @ np.array([1., .4])
            if score < best:
                best = score
                saved = dict(mode=mode, motion=args.motion, anchor=args.anchor, width=args.width, seed=seed, step=step,
                             weights={k: v.cpu() for k, v in net.state_dict().items()})
    print("selected", mode, seed, saved["step"], round(time.monotonic()-start, 2),
          torch.cuda.max_memory_allocated()//2**20, sum(p.numel() for p in net.parameters()), flush=True)
    return saved


def run(args):
    cache = torch.load(args.cache, map_location="cpu", weights_only=True)
    if any(split(n) == 2 for n in cache["names"]):
        raise ValueError("Reserved chapter in acoustic training")
    groups, inner = cache["groups"]
    data = [cache[k].cuda() for k in ("hidden", "mel", "target")]
    basis, centres = dictionary(data, groups)
    samples = list(indices(inner))
    model = Acoustic(data[0].size(1), "latent").cuda()
    model.basis.copy_(basis)
    model.centres.copy_(centres)
    print("parent / latent / codes reconstruction", assess(data, samples, model, True), flush=True)
    state = torch.load(WORK/"inverted/attention.pt", map_location="cpu", weights_only=True)
    for seed in args.seeds:
        for mode in ("direct", "latent", "codes"):
            config = fit(data, groups, samples, basis, centres, args, mode, seed)
            path = args.output/str(seed)/mode
            path.mkdir(parents=True)
            torch.save(dict(state, acoustic=config), path/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--anchor", type=float, default=0.)
    cli.add_argument("--motion", type=float, default=0.)
    cli.add_argument("--width", type=int, default=128)
    cli.add_argument("--steps", type=int, default=600)
    cli.add_argument("--seeds", nargs="+", type=int, default=[718, 719])
    torch.set_num_threads(1)
    run(cli.parse_args())
