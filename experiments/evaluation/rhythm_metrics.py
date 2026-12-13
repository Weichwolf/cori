#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Level-adjusted word spectra, shared voiced points and duration on a frozen panel."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.cadence_data import sample, WORK
from experiments.neural.reset_targets import original
from experiments.neural.turn_score import spans
from experiments.neural.oracle_score import measure
from training.corpus.splits import VALID


def metrics(root, names, remainder):
    panel = sample(False, remainder)
    for key, (clip, *_) in panel.items():
        if int(clip.split("-")[0]) not in VALID:
            raise ValueError("Expected development panel")
        for name in names:
            for ext in (".wav", ".npy", ".gain.npy"):
                if not (root/name/(key+ext)).is_file():
                    raise ValueError(f"Missing frozen reading {name}/{key}{ext}")
    silence = torch.load(WORK/"inverted/attention.pt", map_location="cpu", weights_only=True)["vocab"]["#"]
    results = []
    for key, (clip, part, _, flags) in panel.items():
        data = [original(clip, part)]+[spans(root/m, key, silence) for m in names]
        values = []
        for i, (words, speech, audio, rate, hop) in enumerate(data):
            wave = audio.astype(float)/(32768 if i else 1)
            values.append(measure(wave, words, speech, rate, round(rate*hop), len(flags)))
        mel, pitch, duration, level = map(np.stack, zip(*values))
        mask = np.isfinite(pitch).all(0)
        results.append(dict(key=key, mel=np.sqrt(np.mean((mel[1:]-mel[0])**2, axis=(2, 3))).tolist(),
                            pitch=abs(1200*np.log2(pitch[1:, mask]/pitch[0, mask])).tolist(),
                            duration=abs(duration[1:]-duration[0]).tolist(),
                            level=abs(level[1:]-level[0]).tolist(),
                            support=np.isfinite(pitch).sum(axis=(1, 2)).tolist()))
    (root/"word-metrics.json").write_text(json.dumps(dict(models=names, results=results), allow_nan=False))
    print(names)
    print("voiced support incl reference", np.sum([r["support"] for r in results], axis=0))
    for field in ("mel", "pitch", "duration", "level"):
        x = np.concatenate([r[field] for r in results], 1)
        print(field, x.shape[1], "median", np.median(x, axis=1).round(3),
              "p90", np.percentile(x, 90, axis=1).round(3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("models", nargs="+")
    cli.add_argument("--remainder", action="store_true")
    args = cli.parse_args()
    metrics(args.root, args.models, args.remainder)
