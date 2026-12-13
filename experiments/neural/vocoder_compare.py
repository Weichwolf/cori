#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Check how decoder compensation transfers to text-only controls."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.cadence_data import WORK, freeze, sample
from experiments.evaluation.rhythm_metrics import metrics
from experiments.evaluation.repeat_harmonics import report
from experiments.neural.transition_playback import reference, paired
from experiments.evaluation.listening_pairs import normalize

MODELS = ("inverted", "mel", "spectrum")


def comparison(root, key, data):
    paths = [root/(key+"-original.wav")]+[root/m/(key+".wav") for m in MODELS]
    reference(data[0], data[1], paths[0], WORK/"dash-joins")
    signals = [normalize(p) for p in paths]
    # Limit clips so the audio inspection tool can present one side at a time.
    for suffix, wave in zip(("original", *MODELS), signals, strict=True):
        wave = wave[:5*22050]
        wavfile.write(root/f"{key}-matched-{suffix}.wav", 22050,
                      (wave*(30000/max(np.max(abs(s)) for s in signals))).astype(np.int16))


def run(root, checkpoints, remainder):
    root.mkdir()
    data = sample(False, remainder)
    for model in MODELS:
        folder = WORK/model if model == "inverted" else checkpoints/model
        state = torch.load(folder/"attention.pt", weights_only=True, map_location="cpu")
        freeze(state, data, root/model)
        print("frozen", model, len(data), flush=True)
    for key in data:
        base = np.load(root/MODELS[0]/(key+".npy"))
        for model in MODELS[1:]:
            if not np.array_equal(base, np.load(root/model/(key+".npy"))):
                raise ValueError(f"Mismatched text controls for {key}")
    metrics(root, MODELS, remainder)
    report(root, remainder)
    rows = json.loads((root/"word-metrics.json").read_bytes())["results"]
    errors = [dict(key=r["key"], error=dict(zip(MODELS, np.mean(r["mel"], axis=1)))) for r in rows]
    print("mean word mel per passage",
          np.mean([list(r["error"].values()) for r in errors], axis=0).round(4),
          [paired(errors, "error", MODELS[0], m) for m in MODELS[1:]])
    difference = sorted(rows, key=lambda r: np.mean(r["mel"][2])-np.mean(r["mel"][0]))
    for row in (difference[0], difference[-1]):
        key = row["key"]
        print("extreme", key, np.mean(row["mel"], axis=1).round(3), data[key][2])
        comparison(root, key, data[key])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("checkpoints", type=Path)
    cli.add_argument("--remainder", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.checkpoints, args.remainder)
