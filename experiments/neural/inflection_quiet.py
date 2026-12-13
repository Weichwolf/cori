#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Inspect quiet speech in training inventory without assuming that it is whispered."""

import argparse
from pathlib import Path
import re
import sys

import numpy as np
from scipy.io import wavfile
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.register_data import WORK, scripts, VOWELS, timbre
from inference.models.reading_modes import layout


def quiet(root):
    pattern = re.compile(r"whisper|murmur|softly|quietly|low (?:tone|voice)|"
                         r"under (?:his|her|my) breath|hushed|faint voice")
    for name, _, g, text in scripts(WORK/"dash-joins"):
        if "“" not in text or not pattern.search(text):
            continue
        units = layout(text)
        if not any(not u[2][0] and pattern.search(" ".join(u[3])) for u in units):
            continue
        a, b, i, j = g[0][0], g[-1][1], g[0][2], g[-1][3]
        with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as d:
            idx = d["idx"][a:b]
            words = d["onset"][i:j].cumsum()[idx-i]-1
            wave = d["x"][160*a:160*b]
            hz = d["f0"][a:b]
            vowel = np.array([p[0] in VOWELS for p in d["labels"][idx]])
        ids, y = timbre(wave, words, vowel, 160, 16000)
        print(name, text)
        wavfile.write(root/f"{name}-{a}.wav", 16000, wave)
        for l, r, cues, tokens, *_ in units:
            v = vowel & (words >= l) & (words < r)
            if v.any() and cues[0]:
                colour = y[(ids >= l) & (ids < r)]
                print(" ".join(tokens[:5]), v.sum(), (hz[v] > 0).mean().round(3),
                      np.median(colour, axis=0).round(3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    root = cli.parse_args().root
    root.mkdir()
    torch.set_num_threads(1)
    quiet(root)
