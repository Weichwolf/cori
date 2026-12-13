#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify text-only relative pitch predictions on whole passages."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.style_data import records, WORK, freeze
from experiments.neural.register_render import subset
from experiments.neural.inflection_ceiling import track
from experiments.neural.transition_playback import word_clock, paired, STEP, RATE, reference
from experiments.neural.upper_data import VOWELS
from inference.models.reading_quote_pitch import anchors, layout

MODELS = ("inverted", "point", "interval")


def inspect(clock, bounds):
    values = []
    for words, vowel, hz in clock:
        if any((vowel & (hz > 0) & (words >= a) & (words < b)).sum() < 4 for a,b in bounds):
            return None
        (a, b), (l, r) = bounds
        voice = vowel & (hz > 0)
        cents = 1200*np.log2(hz[voice])
        quote = np.percentile(cents[(words[voice] >= a) & (words[voice] < b)], [50, 90])
        narrator = np.median(cents[(words[voice] >= l) & (words[voice] < r)])
        values.append([*quote, *(quote-narrator)])
    return np.asarray(values)


def measure(root, panel, vocab, development):
    vowels = [v for k,v in vocab.items() if k[0] in VOWELS]
    for key in panel:
        if any(not (root/m/(key+suffix)).exists() for m in MODELS for suffix in (".wav", ".npy")):
            raise ValueError("Incomplete frozen panel")
    results = []
    for key, (name, group, text, _) in panel.items():
        a, b, left, right = group[0][0], group[-1][1], group[0][2], group[-1][3]
        with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as d:
            idx = d["idx"][a:b]
            words = d["onset"][left:right].cumsum()[idx-left]-1
            vowel = np.array([p[0] in VOWELS for p in d["labels"][idx]])
            hz = track(d["x"], 16000, (np.arange(a,b)+.5)*.01, 620)
        clock = [(words, vowel, hz)]
        for model in MODELS:
            x = np.load(root/model/(key+".npy"))
            rate, pcm = wavfile.read(root/model/(key+".wav"))
            hz = track(pcm, rate, (np.arange(len(x))+.5)*STEP/rate, 620)
            clock.append((word_clock(x), np.isin(x[:, 2], vowels), hz))
        units = layout(text)
        for i, n in anchors(units):
            y = inspect(clock, [units[i][:2], units[n][:2]])
            if y is not None:
                results.append(dict(key=key, prediction=y.tolist(), turn=i,
                                    errors=dict(zip(MODELS, np.abs(y[1:]-y[0]).mean(1)))))
    (root/"measurements.json").write_text(json.dumps(results, indent=2))
    pitch = np.array([r["prediction"] for r in results])
    delta = pitch[:, 1:]-pitch[:, :1]
    print(root.name, len(delta), "absolute median, q90, relative median, q90 MAE",
          abs(delta).mean(0).round(2), "sign agreement", (np.sign(pitch[:, 1:, 2]) == np.sign(pitch[:, :1, 2])).mean(0))
    for model in MODELS[1:]:
        print(model, paired(results, "errors", MODELS[0], model))
    if development:
        rankings = np.argsort(abs(delta[:, 1]).mean(1)-abs(delta[:, 0]).mean(1))
        for i in (rankings[0], rankings[-1]):
            key = results[i]["key"]
            print(key, "MAE", abs(delta[i]).mean(1).round(1), panel[key][2])
            reference(*panel[key][:2], root/(key+"-ref.wav"), WORK/"dash-joins")


def run(output, model):
    output.mkdir()
    parent = torch.load(WORK/"inverted/attention.pt", map_location="cpu", weights_only=True)
    dev = {k:r for k,r in records(WORK/"dash-joins", True).items() if list(anchors(layout(r[2])))}
    panels = [("dev", dev), ("internal", subset(4))]
    for label, panel in panels:
        root = output/label
        root.mkdir()
        for m in MODELS:
            state = parent if m == "inverted" else torch.load(model/m/"attention.pt", weights_only=True,
                                                               map_location="cpu")
            freeze(state, panel, root/m)
            print(label, m, len(panel), "frozen", flush=True)
        measure(root, panel, parent["vocab"], label == "dev")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.model)
