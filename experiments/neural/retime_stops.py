#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure high-frequency bursts near matched word-final oral stops."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.cadence_data import sample, WORK
from experiments.neural.reset_targets import original
from experiments.neural.turn_score import spans
from experiments.neural.transition_playback import paired
import torch


def burst(signal, rate, start, end):
    """Peak 10 ms band energy in the last 60 ms relative to word RMS."""
    part = signal[round(rate*start):round(rate*end)].astype(float)
    high = sosfilt(butter(4, [2500, 7000], fs=rate, btype="bandpass", output="sos"), part)
    region = high[-round(rate*.06):]
    power = np.convolve(region**2, np.ones(round(rate*.01))/round(rate*.01), "valid")
    return 10*np.log10(max(1e-8, power.max()/max(1e-12, np.mean(part**2))))


def score(root, remainder):
    metrics = json.loads((root/"word-metrics.json").read_bytes())
    names = metrics["models"]
    panel = sample(False, remainder)
    if list(panel) != [r["key"] for r in metrics["results"]]:
        raise ValueError("Incomplete panel")
    vocab = torch.load(WORK/"inverted/attention.pt", map_location="cpu", weights_only=True)["vocab"]
    rows = []
    for key, (name, part, _, flags) in panel.items():
        x = np.load(root/names[0]/(key+".npy"))
        readings = [original(name, part)]
        for model in names:
            if not np.array_equal(x, np.load(root/model/(key+".npy"))):
                raise ValueError("Timing mismatch")
            readings.append(spans(root/model, key, vocab["#"]))
        with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as ref:
            phones = ref["labels"][ref["idx"][part[0][0]:part[-1][1]]]
        for k in range(len(flags)):
            indices = [np.flatnonzero(active & (words == k)) for words, active, *_ in readings]
            phone = phones[indices[0][-1]]
            if phone not in {"p", "t", "k", "b", "d", "ɡ"} or x[indices[1][-1], 2] != vocab[phone]:
                continue
            target, *values = [burst(wave, sr, idx[0]*hop, (idx[-1]+1)*hop)
                               for idx, (_, _, wave, sr, hop) in zip(indices, readings, strict=True)]
            rows.append(dict(key=key, phone=phone, burst={m: v-target for m, v in zip(names, values)}))
    print(names, len(rows), "burst MAE", np.abs([list(r["burst"].values()) for r in rows]).mean(0))
    print([paired(rows, "burst", names[0], m) for m in names[1:]])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--remainder", action="store_true")
    args = cli.parse_args()
    score(args.root, args.remainder)
