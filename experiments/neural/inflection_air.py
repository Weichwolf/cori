#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Find weakly voiced training quotes even without a reporting phrase."""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.register_data import WORK, scripts, VOWELS, timbre
from inference.models.reading_modes import layout


def candidates(work):
    for name, _, g, text in scripts(work):
        if "“" not in text:
            continue
        a, b, i, j = g[0][0], g[-1][1], g[0][2], g[-1][3]
        with np.load(work/"control-all"/(name+".npz")) as d:
            idx = d["idx"][a:b]
            words = d["onset"][i:j].cumsum()[idx-i]-1
            wave = d["x"][160*a:160*b]
            hz = d["f0"][a:b]
            vowel = np.array([p[0] in VOWELS for p in d["labels"][idx]])
        ids, y = timbre(wave, words, vowel, 160, 16000)
        for l, r, cues, tokens, *_ in layout(text):
            v = vowel & (words >= l) & (words < r)
            if not cues[0] or v.sum() < 24:
                continue
            strength = np.median(y[(ids >= l) & (ids < r), 1])
            fraction = (hz[v] > 0).mean()
            left, right = np.searchsorted(words, [l, r])+a
            yield float(strength*fraction), name, left, right, strength, fraction, " ".join(tokens)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    root = cli.parse_args().root
    root.mkdir()
    torch.set_num_threads(1)
    work = WORK/"dash-joins"
    rows = sorted(candidates(work))
    print(len(rows), "eligible quotes")
    for i, (_, name, l, r, strength, fraction, text) in enumerate(rows[:12]):
        print(i, name, l, r, round(strength, 3), round(fraction, 3), text)
        with np.load(work/"control-all"/(name+".npz")) as d:
            wavfile.write(root/f"{i}.wav", 16000, d["x"][l*160:r*160])
