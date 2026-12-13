#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare stressed vowel trajectories after joint development alignment."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from inference.frontend.text import phone, VOWELS, WORD
from training.corpus.alignment_io import read_tier
from inference.frontend.lexical_stress import load
from inference.frontend.lexical_features import GROUPS


def measure(path, positions):
    import parselmouth
    wave = path.parents[2]/"clips"/(path.stem+".wav")
    pitch = parselmouth.Sound(str(wave)).to_pitch(.01, 85, 420)
    hz = pitch.selected_array["frequency"]
    times = pitch.xs()
    words = [(a, b, w) for a, b, w in read_tier(path, "words") if WORD.fullmatch(w)]
    vowels = [(a, b) for a, b, p in read_tier(path, "phones")
              if p and (label := phone(p)) and label[0] in VOWELS]
    result = {}
    for i, (a, b, w) in enumerate(words):
        spans = [(s, e) for s, e in vowels if a <= (s+e)/2 < b]
        anchor = positions.get((w, len(spans)))
        if len(spans) == 1 and not any(w in group for group in GROUPS):
            anchor = 0
        if anchor is None:
            continue
        start, end = spans[anchor]
        f = hz[(start <= times) & (times < end)]
        if len(f) >= 7 and np.all(f > 0):
            result[i, w, len(spans), anchor] = 1200*np.log2(f[np.linspace(0, len(f)-1, 7).round().astype(int)]/194)
    return result


def scores(y, target):
    peak, ref_peak = y.max(1), target.max(1)
    release, ref_release = peak-y[:, -1], ref_peak-target[:, -1]
    error = y-target
    def mae(values):
        return round(float(np.abs(values).mean()), 2)
    return dict(vowels=len(y), pitch=mae(error), shape=mae(error-error.mean(1, keepdims=True)),
                peak=mae(peak-ref_peak), peak_time_percent=mae((y.argmax(1)-target.argmax(1))*100/6),
                release=mae(release-ref_release), span=mae(np.ptp(y, axis=1)))


def compare(root, positions):
    grid = root/"audit/grids"
    variants = list(json.loads((root/"audit/result/aggregate.json").read_bytes()))
    readings = {name: [] for name in ["original", *variants]}
    for path in sorted(grid.glob("06-*--original.TextGrid")):
        case = path.stem.split("--")[0]
        curves = {name: measure(grid/f"{case}--{name}.TextGrid", positions) for name in readings}
        common = sorted(set.intersection(*(set(items) for items in curves.values())))
        for name, items in curves.items():
            readings[name].extend(items[key] for key in common)
    if not readings["original"]:
        raise ValueError("No common voiced nuclei")
    target = np.stack(readings["original"])
    return {name: scores(np.stack(items), target) for name, items in readings.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("alignment", type=Path, nargs="+")
    cli.add_argument("--stress", type=Path, default=ROOT/"local/cori-speech/hard20/stress.dict")
    args = cli.parse_args()
    for root in args.alignment:
        print(root, json.dumps(compare(root, load(args.stress)), indent=2))
