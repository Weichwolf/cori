#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Estimate harmonicity on the same word phases across frozen readings."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import parselmouth
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.cadence_data import sample, WORK
from experiments.neural.reset_targets import original
from experiments.neural.turn_score import spans


def harmonicity(data, count):
    words, speech, audio, rate, hop = data
    signal = parselmouth.Sound(audio.astype(float), rate)
    hnr = signal.to_harmonicity_cc(time_step=.01, minimum_pitch=85)
    ids = np.flatnonzero(speech & (words >= 0))
    edges = np.searchsorted(words[ids], np.arange(count+1))
    lengths = np.diff(edges)
    if (lengths <= 0).any():
        raise ValueError("Missing word")
    ranks = np.floor(lengths[:, None]*np.arange(.1, 1, .2)).astype(int)
    times = (ids[edges[:-1, None]+ranks]+.5)*hop
    j = np.rint((times-hnr.x1)/hnr.dx).astype(int)
    v = hnr.values[0, j.clip(0, hnr.n_frames-1)]
    return np.where((j >= 0) & (j < hnr.n_frames) & (v > -100), v, np.nan)


def report(root, remainder):
    metrics = json.loads((root/"word-metrics.json").read_bytes())
    panel = sample(False, remainder)
    if list(panel) != [r["key"] for r in metrics["results"]]:
        raise ValueError("Incomplete panel")
    names = metrics["models"]
    silence = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")["vocab"]["#"]
    values = []
    for key, (clip, part, _, flags) in panel.items():
        group = [original(clip, part)]+[spans(root/n, key, silence) for n in names]
        values.append(np.stack([harmonicity(g, len(flags)) for g in group]))
    h = np.concatenate(values, axis=1)
    active = np.isfinite(h).all(0) & (h[0] >= 10)
    print(names, "strong reference", int((h[0] >= 10).sum()), "shared", int(active.sum()))
    print("median HNR", np.median(h[:, active], 1).round(3))
    print("median absolute error", np.median(abs(h[1:, active]-h[0, active]), 1).round(3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--remainder", action="store_true")
    args = cli.parse_args()
    report(args.root, args.remainder)
