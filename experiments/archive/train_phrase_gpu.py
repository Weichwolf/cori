#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit a quantized compiler-side timing and pitch residual from inventory words."""

import argparse
import json
from pathlib import Path

import numpy as np

from training.corpus.corpus_split import EXCLUDED
from experiments.archive.phrase_net import SCALE, pack, predict, unpack


def split(tracks, targets):
    if len(tracks) != len(targets) or set(tracks) & EXCLUDED:
        raise ValueError("Expected inventory-only chapter IDs")
    test = tracks % 5 == 0
    for subset in (test, ~test):
        if not np.isfinite(targets[subset]).any(axis=0).all():
            raise ValueError("Need observed durations and voicing in both chapter splits")
    return test


def train(features, targets, epochs):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(351)
    model = nn.Sequential(nn.Linear(108, 40), nn.Tanh(), nn.Linear(40, 16), nn.Tanh(),
                          nn.Linear(16, 2)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, fused=True)
    x = torch.as_tensor(features, device="cuda", dtype=torch.float32)
    y = torch.as_tensor(targets/SCALE, device="cuda", dtype=torch.float32)
    mask = y.isfinite()
    goal = y.nan_to_num()
    for epoch in range(1, epochs+1):
        for batch in torch.randperm(len(x), device="cuda").split(2048):
            output = model(x[batch])
            errors = F.smooth_l1_loss(output, goal[batch], beta=.6, reduction="none")
            valid = mask[batch]
            loss = ((errors*valid).sum(0)/valid.sum(0).clamp(min=1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        yield epoch, pack([w.detach().cpu().numpy().T for w in model.parameters()])


def fit(tracks, x, y, epochs):
    test = split(tracks, y)
    baseline = np.nanmean(abs(y[test]), axis=0)
    best, chosen = 1., 0
    print("Validation words", test.sum(), "log duration and cent MAE", baseline, flush=True)
    for epoch, layers in train(x[~test], y[~test], epochs):
        errors = np.nanmean(abs(y[test]-predict(unpack(layers), x[test])), axis=0)
        score = np.mean(errors/np.maximum(baseline, 1e-6))
        if score < best:
            best, chosen = score, epoch
            print(epoch, errors, flush=True)
    if not chosen:
        raise ValueError("No quantized checkpoint improved the baseline")
    for _, layers in train(x, y, chosen):
        pass
    return dict(layers=layers, tracks=np.unique(tracks).tolist(), epochs=chosen,
                duration=1., pitch=1.)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("matrix", type=Path)
    cli.add_argument("phrase", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--epochs", type=int, default=32)
    args = cli.parse_args()
    phrase = json.loads(args.phrase.read_bytes())
    with np.load(args.matrix, allow_pickle=False) as data:
        phrase["phrase_net"] = fit(data["tracks"], data["x"], data["y"], args.epochs)
    with args.output.open("x") as stream:
        json.dump(phrase, stream, separators=(",", ":"))
