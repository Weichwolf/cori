#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Learn word and phrase clock adjustments and select on actual rounded durations."""

import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.pace_data import WORK
from inference.models.reading_pace import Pace, features, budget
from inference.models.vocoder import STEP, RATE

SEEDS = (611, 612, 613, 614)
EPOCHS = (0, 1, 2, 4, 8, 12)
MODES = ("lexical", "clock", "phrase", "semantic", "fixed")


def dataset(path):
    parts, phones, targets = torch.load(path, map_location="cpu", weights_only=True)
    x, frames, n = features(phones[:, :-1].numpy(), phones[:, -1].numpy())
    actual = targets[phones[:, 7].bool(), 1].numpy()
    size = torch.tensor([len(words) for words, _, _ in parts])
    if size.sum() != len(x) or np.any(actual <= 0):
        raise ValueError("Inconsistent training clock")
    data = torch.tensor(np.column_stack([frames, n, actual, x]), dtype=torch.float32, device="cuda")
    held = torch.tensor([flag for _, _, flag in parts])
    offsets = size.cumsum(0)-size
    ids = torch.arange(int(size.max()))
    indices = torch.where(ids < size[:, None], offsets[:, None]+ids, -1)
    train = [indices[(~held) & (size > k-8) & (size <= k), :k].cuda()
             for k in range(8, indices.size(1)+8, 8)]
    print("clauses and words", [(int(h.sum()), int(size[h].sum())) for h in (~held, held)])
    return parts, data, [group for group in train if len(group)], indices[held].cuda()


def semantic(parts):
    from inference.models.reading_semantics import vectors
    clauses = [(w, m) for w, m, _ in parts]
    return .25*torch.cat([vectors(clauses[i:i+128], "cuda", all_words=True)
                          for i in range(0, len(clauses), 128)])


def match_total(frames, truth, valid):
    """Give each training clause the predicted speech budget, excluding silence."""
    scale = (frames*valid).sum(1)/(truth*valid).sum(1)
    return truth*scale[:, None]


def rounded(frames, n, shift):
    return torch.maximum(2*n, (frames*shift.exp()).round())


def measure(frames, n, truth, valid, shift, fixed=False):
    pred = budget(frames, n, shift, valid) if fixed else rounded(frames, n, shift)*valid
    delta = pred-truth*valid
    ms = 1000*STEP/RATE
    count = valid.sum()
    diff = (pred.clamp_min(1)/truth.clamp_min(1)).log()
    pairs = valid[:, 1:] & valid[:, :-1]
    return torch.stack([ms*delta.abs().sum()/count, ms*delta.sum(1).abs().mean(),
                        (diff.diff(dim=1).abs()*pairs).sum()/pairs.sum().clamp_min(1),
                        pred.sum()/(truth*valid).sum(), ((pred != frames) & valid).sum()/count])


def objective(frames, n, truth, valid, shift, fixed=False):
    # Forward values use the exact rounded word totals. Differentiate the smooth lengths.
    raw = frames*shift.exp()
    integer = budget(frames, n, shift, valid) if fixed else rounded(frames, n, shift)
    pred = (raw+(integer-raw).detach())*valid
    delta = pred-truth*valid

    def robust(x, beta):
        return F.smooth_l1_loss(x, torch.zeros_like(x), beta=beta, reduction="sum")

    word = robust(delta, 2.)/valid.sum()
    phrase = robust(delta.sum(1)/valid.sum(1).sqrt(), 4.)/len(delta)
    return word+.25*phrase


def fit(data, groups, held, mode, seed):
    torch.manual_seed(seed)
    net = Pace(mode).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.001, fused=True)
    checkpoints, curves = [], []
    for epoch in range(EPOCHS[-1]+1):
        if epoch:
            net.train()
            blocks = [ids for group in groups
                      for ids in group[torch.randperm(len(group), device="cuda")].split(384)]
            for k in torch.randperm(len(blocks)).tolist():
                ids = blocks[k]
                x = data[ids]
                mask = ids >= 0
                shift = net(x[..., 3:], mask, x[..., 0])
                frames, n, truth = x[..., :3].unbind(-1)
                if mode == "fixed":
                    truth = match_total(frames, truth, mask)
                loss = objective(frames, n, truth, mask, shift, mode == "fixed")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step()
        if epoch in EPOCHS:
            net.eval()
            with torch.no_grad():
                x = data[held]
                shift = net(x[..., 3:], held >= 0, x[..., 0])
                curves.append(measure(*x[..., :3].unbind(-1), held >= 0, shift, mode == "fixed").cpu())
                checkpoints.append(({k:v.cpu() for k,v in net.state_dict().items()}, shift.cpu()))
    return checkpoints, torch.stack(curves)


def run(root, path, modes):
    root.mkdir(exist_ok=True)
    parts, data, groups, held = dataset(path)
    parent = torch.load(WORK/"inverted/attention.pt", map_location="cpu", weights_only=True)
    for mode in modes:
        if (root/mode).exists():
            raise FileExistsError(mode)
        rows = torch.cat([data, semantic(parts)], 1) if mode == "semantic" else data
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        fits, curves = zip(*(fit(rows, groups, held, mode, seed) for seed in SEEDS))
        mean = torch.stack(curves).mean(0)
        # Pick the best nonzero checkpoint to compare actual playback against the parent.
        cost = (mean[:, :3]/mean[0, :3]).mean(1)
        index = 1+int(cost[1:].argmin())
        states, shifts = zip(*(f[index] for f in fits))
        stats = measure(*data[held][..., :3].unbind(-1), held >= 0, torch.stack(shifts).mean(0).cuda(), mode == "fixed")
        print(mode, round(time.monotonic()-start, 2), "s", torch.cuda.max_memory_allocated()//2**20, "MiB")
        print(mean.numpy().round(5))
        print("selected", mode, EPOCHS[index], stats.cpu().numpy().round(5), flush=True)
        cfg = dict(mode=mode, states=list(states), epoch=EPOCHS[index], seeds=list(SEEDS))
        (root/mode).mkdir()
        torch.save(dict(parent, pace=cfg), root/mode/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    args = cli.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    run(args.root, args.data, args.modes)
