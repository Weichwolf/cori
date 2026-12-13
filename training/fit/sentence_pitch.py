#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare local and sentence-wide pitch models with a range-preserving loss."""

import argparse
import math
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.fit.prominence_trials import WORK, examples, features
from inference.models.reading_prominence import SentencePitch, sentence_lengths


def indices(parts, device):
    lengths = sentence_lengths([p[:3] for p in parts])
    held = torch.tensor([p[3] for p in parts for _ in p[0]])
    size = torch.tensor(lengths)
    start = size.cumsum(0)-size
    offsets = torch.arange(max(lengths))
    ids = torch.where(offsets < size[:, None], start[:, None]+offsets, -1)
    if ((held[ids] != held[start, None]) & (ids >= 0)).any():
        raise ValueError("Mixed training and validation in one sentence")
    return ids[~held[start]].to(device), ids[held[start]].to(device)


def objective(rows, scores, weight):
    """Return pitch error and within-sentence standard deviation diagnostics."""
    keep = (rows[..., 3:5] >= 2) & (rows[..., 8:10] >= 2)
    pred = rows[..., 1:3]+.5*scores[..., 1:]
    target = rows[..., 6:8]
    count = keep.sum((1, 2))
    total = count.sum().clamp_min(1)
    absolute = ((pred-target).abs()*keep).sum()/total
    robust = (F.smooth_l1_loss(pred, target, reduction="none", beta=.25)*keep).sum()/total

    def spread(x):
        mean = (x*keep).sum((1, 2))/count.clamp_min(1)
        var = ((x-mean[:, None, None]).square()*keep).sum((1, 2))/count.clamp_min(1)
        return (var+.0001).sqrt()

    active = count >= 6
    def average(x):
        return (x*active).sum()/active.sum().clamp_min(1)

    a, b = spread(pred), spread(target)
    distance = average((a-b).abs())
    diagnostics = torch.stack([absolute, distance, average(a), average(b)])*(240/math.log(2))
    return robust+weight*distance, diagnostics


def fit(x, rows, train, held, width, depth, weight, seed, epochs, *, loss_fn=objective, factory=SentencePitch):
    torch.manual_seed(seed)
    net = factory(width, depth).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.0008, fused=True)
    lengths = (train >= 0).sum(1)
    groups = []
    for right in range(8, train.size(1)+8, 8):
        group = train[(lengths > right-8) & (lengths <= right), :right]
        if len(group):
            groups.append(group)
    checkpoints, scores = [], []
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda.reset_peak_memory_stats()
    start.record()

    def batch(ids):
        valid = ids >= 0
        pred = net(x[ids], valid)
        return loss_fn(rows[ids].masked_fill(~valid[..., None], 0), pred, weight)

    for epoch in range(epochs+1):
        if epoch:
            net.train()
            blocks = [batch for group in groups
                      for batch in group[torch.randperm(len(group), device="cuda")].split(192)]
            for index in torch.randperm(len(blocks)).tolist():
                ids = blocks[index]
                opt.zero_grad(set_to_none=True)
                loss, _ = batch(ids)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step()
        if epoch in (0, 1, 2, 4, 8, 12, 16, 24, 32, epochs):
            net.eval()
            with torch.no_grad():
                stats = batch(held)[1].cpu()
            checkpoints.append((epoch, {k:v.cpu() for k,v in net.state_dict().items()}))
            scores.append(stats)
            end.record()
            end.synchronize()
            print(width, depth, weight, seed, epoch, [round(float(v), 2) for v in stats],
                  round(start.elapsed_time(end)/1000, 2), torch.cuda.max_memory_allocated()//2**20,
                  flush=True)
    return checkpoints, torch.stack(scores)


MODES = {"local": (64, 0, 0.), "sentence": (128, 2, 0.),
         "range": (128, 2, .6), "large": (256, 3, .6), "compact": (64, 0, .6),
         "expressive": (128, 2, 1.6), "small": (64, 0, 1.6)}


def train(parts, rows, state, args):
    x, _, _, y = features(parts, rows)
    torch.set_float32_matmul_precision("high")
    train, held = indices(parts, "cuda")
    print("sentences", train.shape, held.shape, flush=True)
    for mode in args.modes:
        width, depth, weight = MODES[mode]
        models, curves = zip(*(fit(x, y, train, held, width, depth, weight, seed, args.epochs)
                               for seed in args.seeds))
        mean = torch.stack(curves).mean(0)
        best = int((mean[:, 0]+.6*mean[:, 1]).argmin())
        epoch = models[0][best][0]
        print("chosen", mode, epoch, mean[best].tolist(), flush=True)
        if epoch:
            config = dict(width=width, depth=depth, mode="pitch", semantic=True, seeds=args.seeds,
                          epoch=epoch, states=[m[best][1] for m in models])
            folder = args.output/mode
            folder.mkdir()
            torch.save(dict(state, prominence=config), folder/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    cli.add_argument("--seeds", type=int, nargs="+", default=[413, 414])
    cli.add_argument("--epochs", type=int, default=12)
    args = cli.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir()
    state = torch.load(WORK/"contrast/masked/attention.pt", map_location="cpu", weights_only=True)
    train(*examples(state), state, args)
