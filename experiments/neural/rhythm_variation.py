#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Calibrate word metrics using two different readings of the same inventory clause."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.rhythm_data import WORK, VALID, training
from experiments.evaluation.rhythm_metrics import measure, original, spans
from experiments.neural.transition_playback import freeze, RATE, write_pcm
from scipy.signal import resample_poly


def pairs(units):
    groups = defaultdict(dict)
    for name, clauses in sorted(units.items()):
        if int(name.split("-")[0]) in VALID:
            continue
        training(name)
        for row in clauses:
            if len(row[4]) >= 3:
                groups[tuple(row[4]), row[5]].setdefault(name, row)
    return {f"pair-{i:03}": list(group.items())[:2] for i, group in enumerate(
        g for g in groups.values() if len(g) >= 2)}


def run(root, models):
    groups = pairs(json.loads((WORK/"dash-joins/clause-units.json").read_bytes()))
    data = {}
    for key, ((name, row), _) in groups.items():
        words, mark = row[4:6]
        data[key] = name, [row], " ".join(words)+mark, [False]*len(words)
    root.mkdir()
    names = [m.name for m in models]
    for model in models:
        state = torch.load(model/"attention.pt", weights_only=True, map_location="cpu")
        freeze(state, data, root/model.name)
        print("frozen", model, len(data), flush=True)
    results = []
    for key, readings in groups.items():
        signals = [original(n, [row]) for n, row in readings]
        for i, (_, _, wave, _, _) in enumerate(signals):
            write_pcm(resample_poly(wave, 441, 320), root/f"{key}-{i}.wav", RATE)
        signals.extend(spans(root/m, key, state["vocab"]["#"]) for m in names)
        values = []
        for i, (words, active, wave, rate, hop) in enumerate(signals):
            audio = wave.astype(float)/(1 if i < 2 else 32768)
            values.append(measure(audio, words, active, rate, round(rate*hop), len(data[key][3])))
        mel, pitch, duration, level = map(np.stack, zip(*values))
        mask = np.isfinite(pitch).all(0)
        row = dict(key=key, text=data[key][2], clips=[n for n, _ in readings])
        for metric, value in (("mel", mel), ("pitch", 1200*np.log2(pitch[:, mask])),
                              ("duration", duration), ("level", level)):
            def distance(a, b):
                d = abs(a-b)
                return np.sqrt((d*d).mean((-2, -1))) if metric == "mel" else d
            row[metric] = np.stack([distance(value[0], value[1]),
                                    *[distance(ref, x) for x in value[2:] for ref in value[:2]]]).tolist()
        results.append(row)
    (root/"pairs.json").write_text(json.dumps(dict(models=names, results=results), allow_nan=False))
    print("human pair and each model vs first and second", names)
    for metric in ("mel", "pitch", "duration", "level"):
        values = np.concatenate([r[metric] for r in results], 1)
        print(metric, values.shape[1], np.median(values, 1).round(3), "p90", np.percentile(values, 90, axis=1).round(3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("models", type=Path, nargs="+")
    args = cli.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.models)
