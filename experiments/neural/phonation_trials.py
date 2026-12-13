#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Probe recoverable spectral changes with and without aligned periodicity."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.phonation_data import VALID, check
from training.corpus.clause_batches import Batches
from inference.models.reading_phonation import Phonation


def dataset(source, cache, held_batches=False):
    rows, labels, strength, mel = torch.load(source, weights_only=True, map_location="cpu")
    pred, pitch = torch.load(cache, weights_only=True, map_location="cpu")
    groups = defaultdict(list)
    reserved = defaultdict(list)
    held = []
    offset = 0
    for name, _, _, _, count in rows:
        track = int(name.split("-")[0])
        check(dict(id=name, track=track, role="inventory"))
        if track in VALID:
            raise ValueError("Inventory training only")
        if hashlib.sha256(name.encode()).digest()[0] < 35:
            reserved[((count+31)//32)*32].append((offset, count))
            held.extend(range(offset, offset+count))
        else:
            groups[((count+31)//32)*32].append((offset, count))
        offset += count
    if offset != len(pred) or mel.shape != pred.shape:
        raise ValueError("Inconsistent cache")
    mask = (labels[:,1] > 0) & (pitch[:,1] >= .7)
    weak = ((.95-strength)/.6).clamp(-.1, 1.)
    print("training inventory", len(rows), "inner held frames", len(held), "eligible vowels",
          mask.sum().item(), "weak", (mask & (weak > .75)).sum().item())
    data = (pred.cuda(), pitch.cuda(), mel.cuda(), mask.cuda(), weak.cuda())
    if held_batches:
        return data, Batches(groups, "cuda"), Batches(reserved, "cuda")
    return data, Batches(groups, "cuda"), torch.tensor(held, device="cuda")


@torch.no_grad()
def diagnostics(model, data, held):
    pred, pitch, mel, mask, weak = data
    ids = held[mask[held]]
    totals = []
    for idx in ids.split(16384):
        x = pred[idx].float()
        y = mel[idx].float()
        bias, delta = model(x, pitch[idx].float())
        w = weak[idx]
        error = x-y
        def measure(e):
            return (e-e.mean(-1, keepdim=True)).abs().mean(-1)*(20/np.log(10))
        errors = [measure(e) for e in (error, error+bias, error+bias+w[:, None]*delta,
                                        error+w[:, None]*delta)]
        totals.append(torch.stack([w, *errors], -1))
    x = torch.cat(totals)
    return torch.stack([x[:,1:].mean(0), x[x[:,0] > .75,1:].mean(0)]).cpu().numpy()


def fit(data, train, held, width, bins, seed, steps):
    pred, pitch, mel, mask, weak = data
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Phonation(width, bins).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    start = time.monotonic()
    for step in range(1, steps+1):
        ids = train.sample(16384, rng)
        valid = (ids >= 0) & mask[ids]
        x, y, w = pred[ids].float(), mel[ids].float(), weak[ids]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            bias, delta = model(x, pitch[ids].float())
        error = x+bias+w[..., None]*delta-y
        # Separate shape from level. Keep a smaller level cost for synthesis.
        gain = error.mean(-1)
        weight = valid*(1+3*w.clamp_min(0))
        cost = (error-gain[..., None]).abs().mean(-1)+.35*gain.abs()+.003*delta.square().mean(-1)
        loss = (cost*weight).sum()/weight.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step in (100, 300, steps):
            print(width, bins, seed, step, diagnostics(model, data, held).astype(float).round(3).tolist())
    print("seconds, MiB", round(time.monotonic()-start, 2), round(torch.cuda.max_memory_allocated()/2**20))
    return model.cpu().state_dict()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--steps", type=int, default=800)
    cli.add_argument("--seeds", type=int, nargs="+", default=[483, 484])
    args = cli.parse_args()
    torch.set_num_threads(1)
    data = dataset(args.source, args.cache)
    args.output.mkdir()
    for mode, width, bins in [("smooth", 64, 12), ("fine", 64, 80), ("wide", 192, 80)]:
        states = [fit(*data, width, bins, seed, args.steps) for seed in args.seeds]
        torch.save(dict(width=width, bins=bins, states=states), args.output/(mode+".pt"))
