#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Predict pause, neighbouring word peaks and quiet interval activity together."""

import argparse
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.fit.punctuation_trials import WORK, VALID, BINS, STEP_MS, MARKS, collect, features, metrics, CHECKS


@lru_cache(maxsize=1)
def acoustic(name):
    with np.load(WORK/"control-all"/(name+".npz")) as data:
        audio = data["x"].reshape(-1, 160)
        power = np.mean(audio**2, 1)
        return data["f0"], 10*np.log10(power.clip(1e-12))


def targets(hz, db, left, right):
    """Adjacent pitch and energy peaks and an unvoiced activity proxy per gap half."""
    def peak(word):
        a, b = (round(t*100) for t in word[:2])
        voiced = hz[a:b]
        voiced = voiced[voiced > 0]
        return (np.quantile(voiced, .8) if len(voiced) >= 3 else np.nan,
                np.quantile(db[a:b], .8) if len(db[a:b]) else np.nan)

    a, b = round(left[1]*100)+6, round(right[0]*100)-6
    mid = (a+b)//2

    def active(start, stop):
        if stop-start < 5:
            return 0.
        mask = (hz[start:stop] == 0) & (db[start:stop] > -56)
        return float(np.convolve(mask.astype(int), np.ones(5), "valid").max() >= 4)

    return (*peak(left), *peak(right), active(a, mid), active(mid, b))


def data():
    rows = collect(WORK/"four-books", sentence=True,
                   annotate=lambda name, a, b: targets(*acoustic(name), a, b))
    tracks, marks, raw, gaps, labels, pairs = zip(*rows)
    held = torch.tensor([t in VALID for t in tracks])
    print("encoding", len(rows), int(held.sum()), flush=True)
    x = features(raw, pairs, "cuda")[:, :len(raw[0])+768].contiguous()
    return (x.cpu(), torch.tensor(gaps), torch.tensor([MARKS.index(m) for m in marks]),
            torch.tensor(labels, dtype=torch.float32), held)


def objective(z, labels, cdf, targets, mode):
    gap, peaks, air = z.split([BINS, 4, 2], -1)
    delta = gap.softmax(-1).cumsum(-1)[:, :-1]-cdf
    loss = delta.square().sum(1).mean()+.2*F.cross_entropy(gap, labels)
    if mode in ("peaks", "joint", "wide"):
        actual = targets[:, :4]
        error = F.smooth_l1_loss(peaks, actual.nan_to_num(), reduction="none")
        loss = loss+(error*actual.isfinite()).mean()
    if mode in ("air", "joint", "wide"):
        loss = loss+F.binary_cross_entropy_with_logits(air, targets[:, 4:])
    return loss


def fit(x, times, aux, held, seed, mode, width):
    from torch import nn
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.size(1), width), nn.SiLU(), nn.Dropout(.3),
                        nn.Linear(width, BINS+6)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.05, fused=True)
    labels = (times/STEP_MS).round().long().clamp(0, BINS-1)
    cdf = (torch.arange(BINS-1, device="cuda") >= labels[:, None]).float()
    train = (~held).nonzero().flatten()
    test = x[held]
    snapshots, scores = [], []
    torch.cuda.reset_peak_memory_stats()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    for epoch in range(1, CHECKS[-1]+1):
        net.train()
        for ids in train[torch.randperm(len(train), device="cuda")].split(512):
            z = net(x[ids])
            loss = objective(z, labels[ids], cdf[ids], aux[ids], mode)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in CHECKS:
            with torch.no_grad():
                z = net.eval()(test)
                scores.append(torch.cat([z[:, :BINS].softmax(-1), z[:, BINS:-2],
                                         z[:, -2:].sigmoid()], 1).cpu())
                snapshots.append({k: v.cpu() for k, v in net.state_dict().items()})
    end.record()
    end.synchronize()
    print("fit", mode, seed, round(start.elapsed_time(end)/1000, 2),
          torch.cuda.max_memory_allocated()//2**20, sum(p.numel() for p in net.parameters()))
    return snapshots, torch.stack(scores)


def gap_weights(snapshot):
    return {k: v[:BINS].clone() if k.startswith("3.") else v for k, v in snapshot.items()}


def train(dataset, args):
    x, times, marks, aux, held = dataset
    base = torch.load(WORK/"punctS/selected/attention.pt", weights_only=True, map_location="cpu")
    aux = aux.clone()
    aux[:, :4:2] = 5*(aux[:, :4:2]/194).log()
    aux[:, 1:4:2] = (aux[:, 1:4:2]+20)/6
    target = aux[held]
    print("held mean", target.nanmean(0), "finite", target.isfinite().sum(0))
    args.output.mkdir()
    batch = [a.cuda() for a in (x, times, aux, held)]
    for mode in args.modes:
        width = 128 if mode == "wide" else 64
        models, curves = zip(*(fit(*batch, seed, mode, width) for seed in args.seeds))
        results = []
        for epoch, pred in zip(CHECKS, torch.stack(curves).mean(0), strict=True):
            stats = metrics(pred[:, :BINS], times[held], marks[held])
            errors = (pred[:, BINS:]-target).abs()
            pitch = errors[:, :4:2].nanmean()*1200/(5*np.log(2))
            db = errors[:, 1:4:2].nanmean()*6
            brier = errors[:, 4:].square().mean()
            print(mode, epoch, stats, round(float(pitch), 2), round(float(db), 3),
                  round(float(brier), 4), flush=True)
            results.append(stats[MARKS.index(",")])
        i = results.index(min(results))
        folder = args.output/mode
        folder.mkdir()
        states = [m[i] for m in models]
        config = dict(size=x.size(1), width=width, states=[gap_weights(s) for s in states],
                      seeds=args.seeds, epoch=CHECKS[i], sentence=True)
        torch.save(dict(base, gaps=config), folder/"attention.pt")
        torch.save(states, folder/"heads.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=[451, 452, 453, 454])
    modes = ["single", "joint", "peaks", "air", "wide"]
    cli.add_argument("--modes", nargs="+", choices=modes, default=modes)
    args = cli.parse_args()
    torch.set_num_threads(1)
    train(data(), args)
