#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure the effect of frame rounding on the internal training holdout."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.coordination_trials import sample, inner, targets
from experiments.neural.transition_playback import word_clock
from inference.models.reading_coordination import predict
from inference.models.vocoder import STEP, RATE


def clock_error(frames, target_log_ratio, correction, gain):
    """Round each speech span once, matching the word retimer."""
    new = np.rint(frames*np.exp(np.clip(gain*correction, -.30, .30)))
    expected = frames*np.exp(target_log_ratio)
    return np.column_stack((new != frames, abs(new-expected)*STEP*1000/RATE,
                            abs(np.log(new/expected))))


def run(root, models):
    states = {m: torch.load(root/m/"attention.pt", weights_only=True, map_location="cpu")
              for m in models}
    silence = states[models[0]]["vocab"]["#"]
    gains = (0, .5, 1, 2, 4, 8)
    results = {m: [] for m in models}
    for key, record in sample(True).items():
        if not inner(record[0]):
            continue
        x, delta, _ = targets(root/"train", key, record, silence, True)
        frames = np.load(root/"train"/(key+".npy"))
        words = word_clock(frames)
        counts = np.bincount(words[(words >= 0) & (frames[:, 2] != silence)])
        for name, state in states.items():
            y = predict(record[2], torch.from_numpy(x), state["cadence"]["coordination"])
            results[name].append(np.stack([clock_error(counts, delta[:, 0], .2*y[:, 0], g) for g in gains]))
    for name, blocks in results.items():
        rows = np.concatenate(blocks, axis=1)
        print(name, rows.shape[1], "words")
        for gain, data in zip(gains, rows):
            print(gain, int(data[:, 0].sum()), data[:, 1:].mean(0).round(6))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("models", nargs="+")
    args = cli.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.models)
