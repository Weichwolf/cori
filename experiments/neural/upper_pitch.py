#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Learn the conditional distribution of median and upper vowel pitch from text."""

import argparse
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.upper_trials import WORK
from inference.models.reading_modes import Register

STEPS = (10, 30, 60, 120, 240)
SEEDS = (781, 782, 783, 784)


def fit(x, y, folds, size, seed):
    torch.manual_seed(seed)
    net = Register(size, 64, 6).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.005)
    quantiles = x.new_tensor([.5, .8, .95])[None, :, None]
    valid = (folds == 4) & y.isfinite().all(1)
    train = (folds != 4) & y.isfinite().all(1)
    a, b = x[train, :size], y[train, None]
    test = x[valid, :size]
    states, predictions = [], []
    for i in range(1, STEPS[-1]+1):
        optimizer.zero_grad(set_to_none=True)
        d = b-net(a).reshape(-1, 3, 2)
        loss = torch.maximum(quantiles*d, (quantiles-1)*d).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        if i in STEPS:
            net.eval()
            with torch.no_grad():
                predictions.append(net(test).reshape(-1, 3, 2))
                states.append({k:v.cpu() for k,v in net.state_dict().items()})
            net.train()
    return states, torch.stack(predictions)


def run(root):
    x, hz, folds = [v.cuda() for v in torch.load(root/"pitch.pt", weights_only=True)]
    y = 4*torch.log2(hz/220)
    valid = (folds == 4) & hz.isfinite().all(1)
    test = y[valid]
    print("inner", len(test), "high", (hz[valid, 1] > 420).sum().item())
    for size in (23, 791, 1559):
        start = time.monotonic()
        configs = [fit(x, y, folds, size, s) for s in SEEDS]
        pred = torch.stack([c[1] for c in configs]).mean(0)
        delta = test[None, :, None]-pred
        q = x.new_tensor([.5, .8, .95])[None, None, :, None]
        scores = torch.maximum(q*delta, (q-1)*delta).mean((1, 2, 3))
        best = int(scores.argmin())
        err = delta[best, :, :, 1]
        print(size, STEPS[best], scores.cpu().numpy().round(5), "coverage",
              (err <= 0).float().mean(0).cpu().numpy().round(3), "median MAE cents",
              (300*err[:, 0].abs().mean()).item(), "seconds", round(time.monotonic()-start, 2))
        torch.save(dict(inputs=size, states=[states[best] for states, _ in configs]),
                   root/f"pitch-{size}.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    torch.set_num_threads(1)
    run(cli.parse_args().root)
