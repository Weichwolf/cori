#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare speech-only, independent and whole-unit losses on punctuation pairs."""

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
from inference.models.reading_asides import Aside, correct, merge

STEPS = (0, 5, 10, 20, 40, 80, 160, 320)


def subset(data, group):
    splits = torch.tensor([split(name) for name in data["names"]])
    keep = splits == group
    slots = data["slots"][keep]
    index = torch.arange(len(keep)*8).view(-1, 8)[keep].flatten()
    lookup = torch.full((len(keep)*8,), -1)
    lookup[index] = torch.arange(len(index))
    local = lookup[slots]
    if ((local < 0) & (slots >= 0)).any():
        raise ValueError("Shared slots cross chapters")
    local[slots < 0] = -1
    items = [data[k][keep].cuda() for k in ("x", "base", "phones", "target")]
    for values in items[1:]:
        torch.testing.assert_close(merge(values, local.cuda()), values)
    return *items, local.cuda()


def errors(pred, target, phones):
    diff = pred-target
    return (diff[phones > 0], diff[phones < 0], diff[:, 2:6].sum(1),
            diff[:, 1:7].sum(1), diff.sum(1))


def metrics(pred, target, phones):
    return torch.stack([e.abs().mean() for e in errors(pred, target, phones)])


def robust(err):
    return F.smooth_l1_loss(err/100, torch.zeros_like(err), beta=.35)


def fit(train, inner, seed, mode):
    torch.manual_seed(seed)
    net = Aside(train[0].shape[-1]).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.0015, fused=True)
    start = time.monotonic()
    saved, curves = [], []
    x, base, phones, target, slots = train
    torch.cuda.reset_peak_memory_stats()
    for step in range(STEPS[-1]+1):
        if step:
            net.train()
            pred = correct(net(x, base, phones), base, phones, slots, mode)
            word, gap, speech, middle, whole = map(robust, errors(pred, target, phones))
            loss = word+gap*.5
            if mode != "parts":
                loss = loss+.4*speech+.25*middle+.25*whole
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        if step in STEPS:
            net.eval()
            with torch.no_grad():
                a, b, c, y, d = inner
                pred = correct(net(a, b, c), b, c, d, mode)
                curves.append(metrics(pred, y, c).cpu())
                saved.append({k: v.cpu() for k, v in net.state_dict().items()})
    print(mode, seed, round(time.monotonic()-start, 2), torch.cuda.max_memory_allocated()//2**20, flush=True)
    return saved, torch.stack(curves)


def run(args):
    data = torch.load(args.cache, weights_only=True, map_location="cpu")
    train, inner = [subset(data, i) for i in (0, 1)]
    args.output.mkdir()
    parent = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    for mode in ("whole", "speech", "parts"):
        saved, curves = zip(*(fit(train, inner, seed, mode) for seed in args.seeds))
        curve = torch.stack(curves).mean(0)
        best = int((curve[1:]/curve[0]).mean(1).argmin())+1
        print(mode, curve.numpy().round(2), "selected", STEPS[best], flush=True)
        folder = args.output/mode
        folder.mkdir()
        config = dict(mode=mode, size=train[0].shape[-1], seeds=args.seeds, steps=STEPS[best],
                      states=[s[best] for s in saved])
        torch.save(dict(parent, asides=config), folder/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=[701, 702, 703, 704])
    args = cli.parse_args()
    setup()
    run(args)
