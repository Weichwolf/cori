#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare continuous and quantized pitch motion on the same sentence clock."""

import argparse
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.shape_book import encode, WIDTH
from experiments.neural.code_teacher import setup, indices
from experiments.neural.rhythm_trials import WORK, range_loss
from inference.models.reading_prominence import condition, sentence_lengths
from inference.models.reading_shape import Shape, membership

STEPS = (0, 25, 50, 100, 200, 400)


def sentences(data):
    indices(data)
    lengths = sentence_lengths(data["parts"])
    n = torch.tensor(lengths)
    start = n.cumsum(0)-n
    pos = torch.arange(max(lengths))
    ids = torch.where(pos < n[:, None], start[:, None]+pos, -1)
    group = data["words"]
    split = data["split"][:, None].expand_as(group)[group >= 0]
    if not torch.equal(group[group >= 0], torch.arange(len(data["rows"]))):
        raise ValueError("Inventory word order changed")
    if ((split[ids] != split[start, None]) & (ids >= 0)).any():
        raise ValueError("Mixed partitions")
    return [ids[split[start] == i].cuda() for i in (0, 1)]


def motion_loss(y, pred, starts):
    keep = (y[..., 3:5] >= 2) & (y[..., 8:10] >= 2)
    err = y[..., 1:3]+.5*pred[..., 1:]-y[..., 6:8]
    same = membership(starts, y[..., 0] > 0)
    sums = same.float() @ torch.stack([(err*keep).sum(-1), keep.float().sum(-1)], -1)
    register = sums[..., :1]/sums[..., 1:].clamp_min(1)
    halves = keep.flatten(1)
    steps = halves[:, 1:] & halves[:, :-1]
    steps[:, 1::2] &= ~starts[:, 1:].bool()
    diff = err.flatten(1).diff(dim=1)

    def avg(x, mask):
        return (x.abs()*mask).sum()/mask.sum().clamp_min(1)

    level = avg(register[..., 0], starts.bool() & (sums[..., 1] > 0))
    shape = avg(err-register, keep)
    motion = avg(diff, steps)
    return torch.stack([level, shape, motion])


def fit(x, rows, train, inner, codes, variant, seed, steps):
    torch.manual_seed(seed)
    net = Shape(128, 2, variant).cuda()
    book, labels = codes
    if variant == "code":
        net.book.copy_(book)
    opt = torch.optim.AdamW(net.parameters(), lr=.0008, fused=True)
    curves, saved = [], []
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()

    def batch(ids):
        valid = ids >= 0
        words = x[ids]
        y = rows[ids].masked_fill(~valid[..., None], 0)
        pred, logits = net.predict(words, valid)
        pitch, stats = range_loss(y, pred, 1.6)
        starts = words[..., WIDTH-5].bool() & valid
        reg, shape, move = changes = motion_loss(y, pred, starts)
        loss = pitch+.3*reg+.4*shape+.25*move
        if variant == "code":
            keep = starts & (labels[ids] >= 0)
            ce = F.cross_entropy(logits.transpose(1, 2), labels[ids], ignore_index=-1, reduction="none")
            loss = loss+.15*(ce*keep).sum()/keep.sum().clamp_min(1)
        return loss, torch.cat([stats[:2], changes*346.246])

    for step in range(steps[-1]+1):
        if step:
            net.train()
            ids = train[torch.randint(len(train), (128,), device="cuda")]
            opt.zero_grad(set_to_none=True)
            batch(ids)[0].backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        if step in steps:
            net.eval()
            with torch.no_grad():
                curves.append(batch(inner)[1].cpu())
                saved.append({k: v.cpu() for k, v in net.state_dict().items()})
    print(variant, seed, round(time.monotonic()-start, 2), torch.cuda.max_memory_allocated()//2**20, flush=True)
    return saved, torch.stack(curves)


def run(args):
    args.output.mkdir()
    data = torch.load(args.cache, weights_only=True, map_location="cpu")
    train, inner = sentences(data)
    print(train.shape, inner.shape, flush=True)
    x = condition(data["x"], data["rows"][:, :5]).cuda()
    rows = data["rows"].cuda()
    codes = {s: encode(data, s) for s in args.seeds}
    parent = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    steps = STEPS+(800,) if args.extend else STEPS
    for variant in args.modes:
        saved, curves = zip(*(fit(x, rows, train, inner, codes[s], variant, s, steps) for s in args.seeds))
        mean = torch.stack(curves).mean(0)
        criterion = (mean/mean[0]).mean(1)
        best = int(criterion[1:].argmin())+1
        print(variant, mean.numpy().round(3), "step", steps[best], flush=True)
        for choice in (("mean", "top") if variant == "code" else ("mean",)):
            config = dict(width=128, depth=2, semantic=True, conditioned=True, mode="pitch",
                          shape=variant, choice=choice, seeds=args.seeds, steps=steps[best],
                          states=[s[best] for s in saved])
            folder = args.output/(variant if choice == "mean" else "top")
            folder.mkdir()
            torch.save(dict(parent, prominence=config), folder/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", nargs="+", type=int, default=[681, 682, 683, 684])
    modes = ["slope", "code", "level", "register"]
    cli.add_argument("--modes", nargs="+", choices=modes, default=modes)
    cli.add_argument("--extend", action="store_true", help="Also check 800 updates")
    args = cli.parse_args()
    setup()
    run(args)
