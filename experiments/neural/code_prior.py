#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Distil inventory contour codes into a text Transformer and measure prediction loss."""

import argparse
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.code_teacher import Teacher, examples, indices, metrics, setup
from experiments.neural.rhythm_trials import WORK, range_loss, timing
from inference.models.reading_codes import Codes
from inference.models.reading_prominence import condition

MODES = {"small": (8, False), "medium": (32, False), "large": (128, False),
         "hybrid": (32, True), "direct": (1, True)}
STEPS = (0, 25, 50, 100, 200, 400)


@torch.no_grad()
def labels(folder, size, seed, data):
    if size == 1:
        return None, [x.new_zeros(len(x), dtype=torch.long) for x in data]
    weights = torch.load(folder/f"{size}-{seed}.pt", map_location="cpu", weights_only=True)
    teacher = Teacher(size)
    teacher.encoder.load_state_dict(weights["encoder"])
    encoder = teacher.encoder.cuda().eval()
    return weights["book"], [encoder(x).argmax(1) for x in data]


def fit(args, x, rows, groups, inputs, mode, seed):
    size, residual = MODES[mode]
    book, (train_y, inner_y) = labels(args.teachers, size, seed, inputs)
    torch.manual_seed(seed)
    net = Codes(args.width, 2, size, residual).cuda()
    if book is not None:
        net.book.copy_(book)
    opt = torch.optim.AdamW(net.parameters(), lr=.0008, fused=True)
    train, inner = groups
    frequency = train_y.bincount(minlength=size).float()
    logfreq = (frequency/frequency.sum()).clamp_min(1e-8).log()
    majority = (inner_y == frequency.argmax()).float().mean()
    labels_inner = rows[inner].masked_fill((inner < 0)[..., None], 0)
    saved, curve = [], []
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for step in range(STEPS[-1]+1):
        if step:
            net.train()
            batch = torch.randint(len(train), (192,), device="cuda")
            ids = train[batch]
            valid = ids >= 0
            pred, logits = net.predict(x[ids], valid)
            target = rows[ids].masked_fill(~valid[..., None], 0)
            loss = F.cross_entropy(logits, train_y[batch])
            if residual:
                loss = .25*loss+range_loss(target, pred, 1.6)[0]+.5*timing(target, pred)[0]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        if step in STEPS:
            net.eval()
            with torch.no_grad():
                pred, logits = net.predict(x[inner], inner >= 0)
                ce = F.cross_entropy(logits, inner_y)
                acc = (logits.argmax(1) == inner_y).float().mean()
                stats = torch.stack([ce, acc, -logfreq[inner_y].mean(), majority])
                curve.append(torch.cat([metrics(labels_inner, pred), stats]).cpu())
                saved.append({k: v.cpu() for k, v in net.state_dict().items()})
    print(mode, seed, round(time.monotonic()-start, 2), torch.cuda.max_memory_allocated()//2**20, flush=True)
    return saved, torch.stack(curve)


def run(args):
    args.output.mkdir()
    cache = torch.load(args.cache, weights_only=True, map_location="cpu")
    groups = indices(cache)
    rows = cache["rows"].cuda()
    inputs = [examples(rows, ids)[2] for ids in groups]
    x = condition(cache["x"], cache["rows"][:, :5]).cuda()
    parent = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    for mode in args.modes:
        size, residual = MODES[mode]
        saved, curves = zip(*(fit(args, x, rows, groups, inputs, mode, s) for s in args.seeds))
        curve = torch.stack(curves).mean(0)
        score = (curve[:, :3]/curve[0, :3]).mean(1) if residual else curve[:, 3]
        best = int(score[1:].argmin())+1
        print(mode, curve.numpy().round(4), "chosen", STEPS[best], flush=True)
        for choice in (("mean",) if residual else ("mean", "top")):
            config = dict(width=args.width, depth=2, codes=size, residual=residual, choice=choice,
                          rhythm=True, conditioned=True, semantic=True, mode="both", seeds=args.seeds,
                          steps=STEPS[best], states=[s[best] for s in saved])
            folder = args.output/(mode if choice == "mean" else mode+"-top")
            folder.mkdir()
            torch.save(dict(parent, prominence=config), folder/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("teachers", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=[671, 672, 673, 674])
    cli.add_argument("--width", type=int, default=128)
    cli.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = cli.parse_args()
    setup()
    run(args)
