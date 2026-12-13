#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Test hard decisions about connected speech and shared acoustic supervision."""

import argparse
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.join_trials import WORK, setup, split, subset, metrics
from inference.models.reading_joins import Connection, connected

STEPS = (10, 25, 50, 100, 200, 400, 800)


def robust(diff):
    return F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=.4, reduction="none")


def fit(train, inner, seed, mode):
    torch.manual_seed(seed)
    x, clock, phones, links, target, aux = train
    net = Connection(x.shape[1]).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.0015, fused=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    saved, preds = [], []
    for step in range(1, STEPS[-1]+1):
        net.train()
        ids = torch.randint(len(x), (256,), device="cuda")
        idx = ((ids[:, None]+torch.arange(-1, 2, device="cuda")) % len(x)).flatten()
        raw = net(x[idx], clock[idx], phones[idx])
        short = target[idx, 1] < 50
        value = connected(raw, clock[idx], phones[idx], links[idx], mode, teacher=short)
        diff = (value[1::3]-target[ids])/100
        loss = robust(diff).mean()+.35*robust(diff.sum(1)).mean()
        if mode != "continuous":
            loss += F.binary_cross_entropy_with_logits(raw[1::3, 5], short[1::3].float())
        if mode != "binary":
            edge = aux[ids]
            loss += .5*(robust(raw[1::3, 6:]-edge.nan_to_num())*edge.isfinite()).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if step in STEPS:
            net.eval()
            with torch.no_grad():
                preds.append(net(*inner[:3]))
                saved.append({k: v.cpu() for k, v in net.state_dict().items()})
    print(mode, seed, round(time.monotonic()-start, 2), torch.cuda.max_memory_allocated()//2**20, flush=True)
    return saved, torch.stack(preds)


def measure(value, target):
    zero = target[:, 1] == 0
    hits = ((value[:, 1] == 0) & zero).sum()
    false = ((value[:, 1] < 50) & (target[:, 1] >= 250)).sum()
    return torch.cat([metrics(value, target), torch.stack([hits, false])])


def run(args):
    args.output.mkdir()
    data = torch.load(args.cache, weights_only=True, map_location="cpu")
    groups = torch.tensor([split(n) for n in data["clips"]])
    train, inner = [subset(data, groups == i) for i in (0, 1)]
    train.append(data["aux"][groups == 0].cuda())
    parent = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    _, b, c, d, y = inner
    base = measure(b, y)
    print("parent", base, "zeros", int((y[:, 1] == 0).sum()), flush=True)
    for mode in ("continuous", "binary", "acoustic"):
        saved, preds = zip(*(fit(train, inner, seed, mode) for seed in args.seeds))
        pred = torch.stack(preds).mean(0)
        for name in ([mode, "guarded"] if mode == "acoustic" else [mode]):
            options = [.5] if mode == "continuous" else [.35, .5, .65, .8]
            curve = torch.stack([measure(connected(r, b, c, d, name, t), y)
                                 for r in pred for t in options]).view(len(STEPS), len(options), -1)
            # Count a false connection over a long pause as an extra 250 ms.
            score = curve[:, :, 3]+.25*curve[:, :, 4]+250*curve[:, :, 7]/len(y)
            best, j = divmod(int(score.argmin()), len(options))
            print(name, curve[:, j].cpu().numpy().round(2), "selected", STEPS[best], options[j], flush=True)
            config = dict(size=train[0].shape[1], mode=name, states=[s[best] for s in saved],
                          steps=STEPS[best], threshold=options[j], seeds=args.seeds)
            folder = args.output/name
            folder.mkdir()
            torch.save(dict(parent, joins=config), folder/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=[709, 710, 711, 712])
    args = cli.parse_args()
    setup()
    run(args)
