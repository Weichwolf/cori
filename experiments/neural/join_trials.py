#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare joint comma timing losses against the same text-derived clock."""

import argparse
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.code_teacher import setup
from experiments.neural.history_data import split
from experiments.neural.rhythm_data import WORK
from inference.models.reading_joins import Joins, corrected

STEPS = (0, 25, 50, 100, 200, 400, 800)


def metrics(value, target):
    diff = value-target
    total = diff.sum(1).abs()
    short = target[:, 1] < 50
    long = target[:, 1] >= 250
    def mean(mask):
        return (mask*total).sum()/mask.sum().clamp_min(1)
    return torch.stack([*diff.abs().mean(0), total.mean(), mean(short), mean(long)])


def subset(data, mask):
    links = data["links"]
    if (links & (mask != mask.roll(1))).any():
        raise ValueError("Split shared word")
    return [data[key][mask].cuda() for key in ("x", "clock", "phones", "links", "target")]


def fit(train, inner, seed, mode):
    torch.manual_seed(seed)
    net = Joins(train[0].shape[1]).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.0015, fused=True)
    start = time.monotonic()
    saved, curves = [], []
    x, clock, phones, links, target = train
    torch.cuda.reset_peak_memory_stats()
    for step in range(STEPS[-1]+1):
        if step:
            net.train()
            # Keep neighbours for all selected boundaries.
            ids = torch.randint(len(x), (256,), device="cuda")
            group = (ids[:, None]+torch.arange(-1, 2, device="cuda")) % len(x)
            idx = group.flatten()
            raw = net(x[idx], clock[idx], phones[idx])
            out = corrected(raw, clock[idx], phones[idx], links[idx], mode)[1::3]
            y = target[ids]
            diff = (out-y)/100
            loss = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=.3)
            if mode in ("joint", "flow"):
                loss = loss+.5*F.smooth_l1_loss(diff.sum(1), torch.zeros_like(diff[:, 0]), beta=.5)
            if mode == "gate":
                loss = F.smooth_l1_loss(diff[:, ::2], torch.zeros_like(diff[:, ::2]), beta=.3)
                loss = loss+F.binary_cross_entropy_with_logits(raw[1::3, 3], (y[:, 1] < 50).float())
            if mode == "flow":
                loss = loss+.25*F.binary_cross_entropy_with_logits(raw[1::3, 3], (y[:, 1] < 50).float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        if step in STEPS:
            net.eval()
            with torch.no_grad():
                a, b, c, d, y = inner
                value = corrected(net(a, b, c), b, c, d, mode) if step else b
                curves.append(metrics(value, y).cpu())
                saved.append({k: v.cpu() for k, v in net.state_dict().items()})
    print(mode, seed, round(time.monotonic()-start, 2), torch.cuda.max_memory_allocated()//2**20, flush=True)
    return saved, torch.stack(curves)


def run(args):
    args.output.mkdir()
    data = torch.load(args.cache, weights_only=True, map_location="cpu")
    groups = torch.tensor([split(n) for n in data["clips"]])
    print("groups", groups.bincount(), flush=True)
    train, inner = [subset(data, groups == i) for i in (0, 1)]
    parent = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    for mode in args.modes:
        saved, curves = zip(*(fit(train, inner, s, mode) for s in args.seeds))
        curve = torch.stack(curves).mean(0)
        score = (curve[:, :4]/curve[0, :4]).mean(1)
        best = int(score[1:].argmin())+1
        print(mode, curve.numpy().round(2), "selected", STEPS[best], flush=True)
        config = dict(size=train[0].shape[1], mode=mode, states=[s[best] for s in saved],
                      steps=STEPS[best], seeds=args.seeds)
        folder = args.output/mode
        folder.mkdir()
        torch.save(dict(parent, joins=config), folder/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", nargs="+", type=int, default=[691, 692, 693, 694])
    modes = ["joint", "flow", "gap", "separate"]
    cli.add_argument("--modes", nargs="+", choices=modes+["gate"], default=modes)
    args = cli.parse_args()
    setup()
    run(args)
