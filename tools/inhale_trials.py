#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure pause energy only after waveform renders and development alignment."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt


def level(path):
    rate, y = wavfile.read(path)
    if rate != 44100 or y.ndim != 1:
        raise ValueError("Expected 44.1 kHz mono development audio")
    y = y.astype(float)
    power = np.mean(y[:len(y)//882*882].reshape(-1, 882)**2, axis=1)
    active = np.percentile(power, 90)
    if active <= 0:
        raise ValueError("Silent reading")
    band = sosfilt(butter(4, [700, 4500], btype="bandpass", fs=rate, output="sos"), y)
    return band**2/active


def peak(power, start, end):
    """Peak 60 ms noise energy, omitting 70 ms near each speech edge."""
    region = power[round(44100*(start+.07)):round(44100*(end-.07))]
    size = 2646
    sums = np.cumsum(np.r_[0., region])
    return 10*np.log10(1e-12+np.max(sums[size:]-sums[:-size])/size)


def compare(root, baseline, variants):
    cases = defaultdict(list)
    with (root/"audit/result/words.csv").open() as f:
        for row in csv.DictReader(f):
            if row["variant"] != baseline or not row["reference_gap_ms"]:
                continue
            ref, gen = [float(row[k+"_gap_ms"])/1000 for k in ("reference", "generated")]
            if min(ref, gen) >= .3:
                cases[row["case"]].append((float(row["original_start"]), ref,
                                            float(row["generated_start"]), gen))
    pairs = []
    for case, gaps in cases.items():
        original, *rendered = [level(root/"clips"/f"{case}--{name}.wav")
                               for name in ["original", baseline, *variants]]
        if len(set(map(len, rendered))) != 1:
            raise ValueError("Requires identical generated timing")
        for a, ref, b, gen in gaps:
            pairs.append([peak(original, a-ref, a), *[peak(y, b-gen, b) for y in rendered]])
    return np.asarray(pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline")
    parser.add_argument("variants", nargs="+")
    args = parser.parse_args()
    pairs = compare(args.root, args.baseline, args.variants)
    print(len(pairs), "common gaps")
    for name, gap in zip(["original", args.baseline, *args.variants], pairs.T, strict=True):
        print(name, "quartiles", np.percentile(gap, [25, 50, 75]).round(1),
              "MAE", round(abs(gap-pairs[:, 0]).mean(), 2),
              "bias", round((gap-pairs[:, 0]).mean(), 2))
