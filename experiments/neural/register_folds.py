#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure projected speech on out-of-fold chapters of the training inventory."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.register_render import WORK, subset, SEEDS, targets, fit, freeze, alternatives, layout
from experiments.neural.register_score import compare


def run(root):
    x = torch.load(root/"features.pt", weights_only=True).cuda()[:, :791]
    rows = json.loads((root/"data.json").read_bytes())
    y, _ = targets(rows, x.device)
    folds = torch.tensor([int(r["name"].split("-")[0])%5 for r in rows], device=x.device)
    calls = []
    for fold in range(5):
        out = root/f"fold{fold}"
        data = subset(fold)
        if not data:
            continue
        out.mkdir()
        print("fold", fold, len(data), flush=True)
        parent = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
        freeze(parent, data, out/"inverted")
        states = [fit(x, y, folds == fold, 48, None, s, x[:0], 40) for s in SEEDS]
        for name, gain in (("direct", 1.), ("boost", 2.5)):
            config = dict(inputs=791, states=states, silence=parent["vocab"]["#"],
                          centres=None, pitch_gain=gain)
            parent["style"] = dict(modes=config)
            parent["relative"]["modes"] = config
            freeze(parent, data, out/name)
        compare(out, fold, True)
        for name, _, text, _ in data.values():
            for _, actual, neutral in alternatives(layout(text)):
                verb, = [x for x, y in zip(actual[1], neutral[1], strict=True) if x != y]
                calls.append((int(name.split("-")[0]), verb))
    errors = np.concatenate([np.load(path) for path in sorted(root.glob("fold*/errors.npy"))])
    summarize(calls, errors)


def summarize(calls, errors):
    if len(calls) != len(errors):
        raise ValueError("Mismatched calls and measurements")
    shared = np.isfinite(errors).all(1, keepdims=True)
    print("overall", len(errors), shared.sum(0), np.nanmean(np.where(shared, abs(errors), np.nan), 0))

    pitch = abs(errors[:, :, :2]).mean(-1)
    level = abs(errors[:, :, 3])
    for verb in sorted({v for _, v in calls}):
        mask = [v == verb for _, v in calls]
        print(verb, sum(mask), pitch[mask].mean(0), level[mask].mean(0))
    tracks = np.array([t for t, _ in calls])
    unique = np.unique(tracks)
    draws = np.random.default_rng(755).integers(len(unique), size=(10000, len(unique)))
    for x in (pitch, level):
        by_track = np.stack([np.r_[len(x[tracks == t]), x[tracks == t].sum(0)] for t in unique])
        samples = by_track[draws].sum(1)
        delta = (samples[:, 2:]-samples[:, 1:2])/samples[:, :1]
        print("chapters", len(unique), "interval", np.percentile(delta, [2.5, 97.5], axis=0))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    torch.set_num_threads(1)
    run(cli.parse_args().root)
