#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure peak and median vowel pitch after freezing the complete call panel."""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.upper_data import WORK, track, RATE, STEP, VOWELS
from experiments.neural.register_render import subset, alternatives, layout
from experiments.neural.transition_playback import word_clock
from experiments.evaluation.listening_pairs import normalize

MODELS = ("base", "median", "upper", "strong")


def measure(root):
    data = subset(4)
    for key in data:
        for name in MODELS:
            for ext in (".wav", ".npy"):
                if not (root/name/(key+ext)).exists():
                    raise ValueError("Missing frozen panel")
    vowels = torch.load(root/"upper/attention.pt", map_location="cpu",
                        weights_only=True)["projection"]["vowels"]
    for key, (name, g, text, _) in data.items():
        a, b = g[0][0], g[-1][1]
        i, j = g[0][2], g[-1][3]
        with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as d:
            idx = d["idx"][a:b]
            ids = d["onset"][i:j].cumsum()[idx-i]-1
            hz = track(d["x"], 16000, (np.arange(a, b)+.5)*.01, 620)
            vowel = np.array([p[0] in VOWELS for p in d["labels"][idx]])
            wave = resample_poly(d["x"][160*a:160*b], 441, 320)
        wavfile.write(root/(key+".wav"), RATE, np.rint(wave.clip(-1, 1)*32767).astype(np.int16))
        sources = [(ids, vowel, hz, RATE*.01, "")]
        for m in MODELS:
            f = np.load(root/m/(key+".npy"))
            rate, pcm = wavfile.read(root/m/(key+".wav"))
            pitch = track(pcm, rate, (np.arange(len(f))+.5)*STEP/rate, 620)
            sources.append((word_clock(f), np.isin(f[:, 2], vowels), pitch, STEP, m))
        units = layout(text)
        for n, _, _ in alternatives(units):
            l, r, _, tokens, *_ = units[n]
            clips, pitches = [], []
            for words, v, pitch, hop, m in sources:
                x = pitch[(words >= l) & (words < r) & v & (pitch > 0)]
                if len(x) < 3:
                    break
                pitches.append(np.percentile(x, [50, 90]))
                start = round(np.searchsorted(words, l)*hop)
                audio = normalize(root/m/(key+".wav"))
                clips.extend([audio[max(0, start-1200):start+2*RATE], np.zeros(5000)])
            else:
                out = np.concatenate(clips)
                wavfile.write(root/(key+"-panel.wav"), RATE, (29000*out/abs(out).max()).astype(np.int16))
                print(key, " ".join(tokens), np.round(np.array(pitches)[:, 1]))
                yield np.array(pitches)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    torch.set_num_threads(1)
    values = np.stack(list(measure(cli.parse_args().root)))
    print(len(values), "above 420", (values[:, :, 1] > 420).sum(0))
    print("MAE cents", abs(1200*np.log2(values[:, 1:]/values[:, :1])).mean(0))
