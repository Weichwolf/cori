#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Train discrete clause contours on aligned inventory residuals only."""

import argparse
import os
from pathlib import Path
import sys
import time

import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.rhythm_trials import range_loss, timing
from experiments.neural.history_data import split as partition
from inference.models.reading_codes import basis, BINS


def indices(data):
    if data["split"].tolist() != [partition(name) for name in data["names"]]:
        raise ValueError("Invalid inventory partition")
    sizes = torch.tensor([len(p[0]) for p in data["parts"]])
    offset = sizes.cumsum(0)-sizes
    pos = torch.arange(int(sizes.max()))
    ids = torch.where(pos < sizes[:, None], offset[:, None]+pos, -1)
    groups = data["groups"]
    ordered = groups[groups >= 0]
    if not torch.equal(ordered, torch.arange(len(sizes))) or sizes.sum() != len(data["rows"]):
        raise ValueError("Inconsistent passage order")
    split = data["split"][:, None].expand_as(groups)[groups >= 0]
    return [ids[split == i].cuda() for i in (0, 1)]


def targets(rows):
    valid = torch.cat([(rows[..., :1] > 0) & (rows[..., 5:6] > 0),
                       (rows[..., 3:5] >= 2) & (rows[..., 8:10] >= 2)], -1)
    duration = 5*(rows[..., 5:6].clamp_min(1)/rows[..., :1].clamp_min(1)).log()
    pitch = 2*(rows[..., 6:8]-rows[..., 1:3])
    return torch.cat([duration, pitch], -1).clamp(-2, 2)*valid, valid.float()


def examples(rows, ids):
    y = rows[ids].masked_fill((ids < 0)[..., None], 0)
    grid = basis(ids >= 0)
    delta, mask = targets(y)
    count = grid.transpose(1, 2) @ mask
    mean = (grid.transpose(1, 2) @ delta)/count.clamp_min(.001)
    return y, grid, torch.cat([mean, count.clamp_max(1)], -1).flatten(1), delta, mask


class Teacher(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(6*BINS, 128), nn.SiLU(), nn.Linear(128, size))
        self.knots = nn.Parameter(torch.randn(size, BINS, 3)*.2)

    def forward(self, x, grid):
        prob = self.encoder(x).softmax(-1)
        hard = torch.zeros_like(prob).scatter_(1, prob.argmax(1, keepdim=True), 1.)
        weight = hard+(prob-prob.detach())
        choice = (weight @ self.knots.tanh().flatten(1)).view(-1, BINS, 3)
        return grid @ choice, prob


def metrics(rows, pred):
    return torch.stack([*range_loss(rows, pred, 1.6)[1][:2], timing(rows, pred)[1][0]])


def fit(train, inner, size, seed):
    torch.manual_seed(seed)
    net = Teacher(size).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.005, fused=True)
    start = time.monotonic()
    for step in range(1501):
        if step:
            ids = torch.randint(len(train[0]), (512,), device="cuda")
            grid, features, delta, mask = [t[ids] for t in train[1:]]
            pred, prob = net(features, grid)
            error = F.smooth_l1_loss(pred, delta, reduction="none", beta=.5)
            freq = prob.mean(0)
            loss = (error*mask).sum()/mask.sum()+.03*(freq*freq.clamp_min(1e-8).log()).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if step in (0, 100, 500, 1500):
            with torch.no_grad():
                y, grid, x = inner[:3]
                pred, prob = net(x, grid)
                used = prob.argmax(1).bincount(minlength=size)
                print(size, seed, step, metrics(y, pred).tolist(), int((used > 0).sum()),
                      round(float(used.max()/len(x)), 3), round(time.monotonic()-start, 2), flush=True)
    with torch.no_grad():
        return dict(book=net.knots.tanh().cpu(), encoder=net.encoder.cpu().state_dict())


def setup():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("high")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--sizes", type=int, nargs="+", default=[8, 32, 128])
    cli.add_argument("--seeds", type=int, nargs="+", default=[671, 672, 673, 674])
    args = cli.parse_args()
    setup()
    args.output.mkdir()
    data = torch.load(args.cache, map_location="cpu", weights_only=True)
    ids = indices(data)
    rows = data["rows"].cuda()
    train, inner = [examples(rows, i) for i in ids]
    print([i.shape for i in ids], metrics(inner[0], inner[3]*0).tolist(), flush=True)
    for size in args.sizes:
        for seed in args.seeds:
            torch.save(fit(train, inner, size, seed), args.output/f"{size}-{seed}.pt")
