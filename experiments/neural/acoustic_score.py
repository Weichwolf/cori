#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare spectral motion after vocoding, with a passage-level paired bootstrap."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.cadence_data import sample, WORK
from experiments.neural.transition_playback import reference, RATE
from inference.models.vocoder import spectrum


def motion(path):
    rate, pcm = wavfile.read(path)
    if rate != RATE or pcm.ndim != 1 or not pcm.any():
        raise ValueError("Expected nonempty mono reading")
    mel = spectrum(torch.from_numpy(pcm.astype(np.float32)/32768))
    power = mel.mul(2).logsumexp(-1)
    active = power > power.max()-3*np.log(10)
    result = []
    for lag in (1, 4, 12):
        keep = active[lag:] & active[:-lag]
        result.append((mel[lag:]-mel[:-lag]).abs()[keep].mean(0))
    return torch.stack(result).numpy()


def report(root, remainder):
    metrics = json.loads((root/"word-metrics.json").read_bytes())
    names = metrics["models"]
    panel = sample(False, remainder)
    if list(panel) != [r["key"] for r in metrics["results"]]:
        raise ValueError("Expected a complete scored panel")
    results = []
    for row in metrics["results"]:
        key = row["key"]
        name, part, *_ = panel[key]
        path = root/(key+".wav")
        reference(name, part, path, WORK/"dash-joins")
        target = motion(path)
        pred = np.stack([motion(root/m/path.name) for m in names])
        error = abs(pred-target).mean((1, 2))
        results.append([np.mean(row["mel"], 1), error])
    data = np.stack(results)
    rng = np.random.default_rng(720)
    ids = rng.integers(len(data), size=(10000, len(data)))
    print(names)
    for i, label in enumerate(("word mel", "motion")):
        scores = data[:, i]
        delta = scores-scores[:, :1]
        print(label, scores.mean(0).round(5), "wins", (delta < 0).sum(0))
        print(np.percentile(delta[ids].mean(1), [2.5, 97.5], axis=0).round(5))
        for m, diff in zip(names[1:], delta.T[1:]):
            print(m, [(metrics["results"][k]["key"], round(float(diff[k]), 4))
                      for k in (diff.argmin(), diff.argmax())])
    (root/"acoustic.json").write_text(json.dumps(data.tolist(), allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--remainder", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    report(args.root, args.remainder)
