#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Check projected pitch above 420 Hz on both reference and frozen reader PCM."""

import argparse
from pathlib import Path
import sys

import numpy as np
import parselmouth
from scipy.io import wavfile
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.inflection_score import (WORK, MODELS, panels, summarize, layout, alternatives,
                                    LIMIT, STEP, RATE, errors, word_clock)


def track(wave, rate, times, ceiling):
    pitch = parselmouth.Sound(wave.astype(float), rate).to_pitch(.01, 85, ceiling)
    index = np.rint((times-pitch.x1)/pitch.dx).astype(int).clip(0, pitch.n_frames-1)
    return pitch.selected_array["frequency"][index]


def check(root, cases):
    silence = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")["vocab"]["#"]
    for training in (True, False):
        totals, summary = [], []
        for fold, data in cases:
            if (fold >= 0) != training:
                continue
            folder = root/f"fold{fold}"
            for key, (name, group, text, _) in data.items():
                a, b = group[0][0], group[-1][1]
                i, j = group[0][2], group[-1][3]
                with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as d:
                    idx = d["idx"][a:b]
                    words = d["onset"][i:j].cumsum()[idx-i]-1
                    sources = [(d["x"], 16000, (np.arange(a, b)+.5)*.01, words, d["labels"][idx] != "#")]
                for m in MODELS:
                    f = np.load(folder/m/(key+".npy"))
                    rate, wave = wavfile.read(folder/m/(key+".wav"))
                    sources.append((wave, rate, (np.arange(len(f))+.5)*STEP/rate,
                                    word_clock(f), f[:, 2] != silence))
                units = layout(text)
                indices = ([k for k, _, _ in alternatives(units)] if training else
                           [k for k, u in enumerate(units) if u[2][0]])
                clocks, counts = [], []
                for ceiling in (420, 620):
                    for wave, rate, times, ids, speech in sources:
                        hz = track(wave, rate, times, ceiling)
                        clocks.append(summarize(ids, speech, 1200*np.log2(hz.clip(min=1)/194), hz > 0, 1))
                        counts.append((ids, speech, hz))
                for n in indices:
                    l, r = units[n][:2]
                    if r-l > LIMIT:
                        continue
                    x = np.stack(clocks)[:, l:r]
                    common = x[:, :, 3:].min(0)
                    x[:, :, 3:] = common
                    if (common >= 2).sum() < 2:
                        continue
                    summary.append([errors(x[:4]), errors(x[4:])])
                    totals.append([((ids >= l) & (ids < r) & speech & (hz > 420)).sum()
                                   for ids, speech, hz in counts[4:]])
        print("calls" if training else "quotes", len(summary), "above 420", np.sum(totals, 0),
              "turns", np.sum(np.array(totals) > 0, 0))
        print(np.mean(summary, 0).round(2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    root = cli.parse_args().root
    cases = list(panels())
    for fold, data in cases:
        for key in data:
            for m in MODELS:
                for suffix in (".wav", ".npy"):
                    if not (root/f"fold{fold}"/m/(key+suffix)).exists():
                        raise ValueError("Missing frozen predictions")
    check(root, cases)
