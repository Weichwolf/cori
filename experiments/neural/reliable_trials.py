#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare confidence weighting of local pitch and sentence spread."""

import argparse
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.fit.sentence_pitch import WORK, fit, objective
from experiments.neural.peak_trials import ensemble

SEEDS = [413, 414, 415, 416]


def weighted(rows, scores, weight, *, spread):
    # Report the original metrics on every eligible half, independent of confidence.
    if not torch.is_grad_enabled():
        return objective(rows, scores, weight)
    valid = (rows[..., 3:5] >= 2) & (rows[..., 8:10] >= 2)
    pred = rows[..., 1:3]+.5*scores[..., 1:]
    target = rows[..., 6:8]
    mass = valid*(.1+.9*rows[..., 10:12].square())
    if rows.size(-1) == 14:
        mass = mass*rows[..., 12:14]
    point = F.smooth_l1_loss(pred, target, reduction="none", beta=.25)
    point = (mass*point).sum()/mass.sum().clamp_min(1e-6)
    w = mass if spread else valid.float()
    denom = w.sum((1, 2)).clamp_min(1e-6)

    def std(x):
        centre = (x*w).sum((1, 2))/denom
        var = ((x-centre[:, None, None]).square()*w).sum((1, 2))/denom
        return (var+.0001).sqrt()

    active = valid.sum((1, 2)) >= 6
    distance = ((std(pred)-std(target)).abs()*active).sum()/active.sum().clamp_min(1)
    return point+weight*distance, None


def append_votes(rows, train, votes):
    ids = train[train >= 0]
    if len(votes) != len(rows) or not torch.equal(rows[ids, 5:6], votes[ids, :1]) or not torch.equal(
            rows[ids, 8:10], votes[ids, 3:5]):
        raise ValueError("Pitch confidence and target clocks differ")
    confidence = torch.ones_like(rows[:, 1:3])
    confidence[ids] = votes[ids, 1:3]
    return torch.cat([rows, confidence], 1)


def balance(rows, train):
    """Retain total training mass within each 40 Hz target band."""
    selected = torch.zeros(len(rows), dtype=torch.bool, device=rows.device)
    selected[train[train >= 0]] = True
    eligible = selected[:, None] & (rows[:, 3:5] >= 2) & (rows[:, 8:10] >= 2)
    bins = (194*(rows[:, 6:8]/5).exp()/40).long()
    weights = .1+.9*rows[:, 10:12].square()
    factor = torch.ones_like(weights)
    for band in bins[eligible].unique():
        mask = eligible & (bins == band)
        factor[mask] = weights[mask].mean().reciprocal()
    return torch.cat([rows, factor], 1)


def run(root, modes):
    x, rows, train, held = torch.load(root/"data.pt", weights_only=True)
    if modes != ["plain"]:
        votes = torch.load(root/"labels.pt", weights_only=True)
        rows = append_votes(rows, train, votes)
        data = rows[train[train >= 0]]
        hz = 194*(data[:, 6:8]/5).exp()
        for lo, hi in ((0, 120), (120, 160), (160, 240), (240, 320), (320, 450)):
            band = (data[:, 8:10] >= 2) & (hz >= lo) & (hz < hi)
            confidence = data[:, 10:12][band]
            print("target Hz, halves, low agreement", lo, hi, len(confidence),
                  float((confidence < .75).float().mean()))
        valid = (data[:, 3:5] >= 2) & (data[:, 8:10] >= 2)
        conf = data[:, 10:12][valid]
        err = (data[:, 1:3]-data[:, 6:8]).abs()[valid]*346.247
        for group in (conf == 1, (conf < 1) & (conf >= .75), conf < .75):
            print("halves and base MAE", int(group.sum()), float(err[group].mean()))
    torch.set_float32_matmul_precision("high")
    x, rows, train, held = [v.cuda() for v in (x, rows, train, held)]
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    print("current", ensemble(state["prominence"], x, rows, held).tolist())
    for mode in modes:
        print("mode", mode, flush=True)
        targets = balance(rows, train) if mode == "balanced" else rows

        def loss(r, s, weight):
            if mode == "plain":
                return objective(r, s, weight)
            return weighted(r, s, weight, spread=mode in ("both", "balanced"))
        fits, curves = zip(*(fit(x, targets, train, held, 128, 2, 1.6, seed, 12, loss_fn=loss)
                             for seed in SEEDS))
        mean = torch.stack(curves).mean(0)
        index = int((mean[:, 0]+.6*mean[:, 1]).argmin())
        epoch = fits[0][index][0]
        config = dict(state["prominence"], epoch=epoch, seeds=SEEDS, states=[f[index][1] for f in fits])
        print("curve", mean.numpy().round(2))
        print("chosen", mode, epoch, ensemble(config, x, rows, held).tolist(), flush=True)
        if epoch:
            (root/mode).mkdir()
            torch.save(dict(state, prominence=config), root/mode/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("modes", nargs="+", choices=["plain", "point", "both", "balanced"])
    args = cli.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.modes)
