#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Screen within-turn pitch models with and without an explicit span objective."""

import argparse
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.inflection_data import LIMIT
from inference.models.reading_inflection import Inflection, centered
from training.corpus.splits import VALID

SEEDS = (761, 762, 763)
STEPS = (0, 20, 60, 150, 300, 600)


def load(root):
    d = torch.load(root/"turns.pt", weights_only=True)
    if set(d["tracks"].tolist()).intersection(VALID):
        raise ValueError("Training chapters only")
    def pad(key):
        return torch.nn.utils.rnn.pad_sequence(d[key].split(d["lengths"]), batch_first=True).cuda()
    valid = (torch.arange(LIMIT)[None, :] < torch.tensor(d["lengths"])[:, None]).cuda()
    y = pad("y")
    mask = y.isfinite() & valid[..., None]
    return pad("x"), valid, centered(y.nan_to_num()/180, mask), mask, d["tracks"].cuda()%5


def span(z, mask):
    return (z.masked_fill(~mask, -100).amax((1, 2))-z.masked_fill(~mask, 100).amin((1, 2)))


def fit(data, fold, args, weight, seed, steps=None):
    x, valid, y, mask, folds = data
    torch.manual_seed(seed)
    net = Inflection(**args).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    train = torch.where(folds != fold)[0]
    test = torch.where(folds == fold)[0]
    history = []
    for step in range((steps or STEPS[-1])+1):
        if steps is None and step in STEPS:
            net.eval()
            with torch.no_grad():
                pred = net(x[test], valid[test]) if step else torch.zeros_like(y[test])
                history.append(centered(pred, mask[test]))
            net.train()
        if step == (steps or STEPS[-1]):
            break
        idx = train[torch.randint(len(train), (256,), device=x.device)]
        m = mask[idx]
        target = y[idx].clamp(-4, 4)
        pred = centered(net(x[idx], valid[idx]), m)
        error = F.smooth_l1_loss(pred, target, beta=.4, reduction="none")
        loss = error.sum((1, 2))/m.sum((1, 2))
        if weight:
            loss = loss+weight*F.smooth_l1_loss(span(pred, m), span(target, m),
                                                beta=.4, reduction="none")
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
    return torch.stack(history) if steps is None else net.cpu().state_dict()


def run(root):
    data = load(root)
    x, valid, y, mask, folds = data
    held = folds == 2
    y, mask = y[held], mask[held]
    expressive = x[held, 0, 1:3].bool().any(1)
    print("held, expressive", len(y), expressive.sum().item(), flush=True)
    for semantic, depth, width, weight in [(False, 2, 64, 0), (True, 0, 64, 0),
                                           (True, 2, 64, 0), (True, 2, 128, 0),
                                           (True, 2, 64, .1), (True, 2, 64, .3)]:
        begin = time.monotonic()
        args = dict(semantic=semantic, depth=depth, width=width)
        p = torch.stack([fit(data, 2, args, weight, seed) for seed in SEEDS])
        errors = (p-y).abs().sum((-2, -1))/mask.sum((1, 2))*180
        pred = p.mean(0)
        mae = (pred-y).abs().sum((-2, -1))/mask.sum((1, 2))*180
        span_error = torch.stack([(span(z, mask)-span(y, mask)).abs()*180 for z in pred])
        best = int(mae.mean(1).argmin())
        print(args, weight, "best", STEPS[best], "seconds", round(time.monotonic()-begin, 2),
              "seeds", errors[:, best].mean(1).cpu().numpy().round(2))
        for key, value in (("all", mae), ("expressive", mae[:, expressive]), ("span", span_error)):
            print(key, value.mean(1).cpu().numpy().round(2), flush=True)
    print("peak MiB", torch.cuda.max_memory_allocated()/2**20)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    torch.set_num_threads(1)
    run(cli.parse_args().root)
