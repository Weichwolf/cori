#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure selected mixture densities and actual separation of rendered alternatives."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.mixture_trials import WORK, indices, condition, features, Trajectories, loss
from experiments.neural.reliable_score import measurements, FLOORS, sample, STEP, RATE, word_clock


@torch.inference_mode()
def audit(models):
    parts, rows = torch.load(WORK/"peak-data.pt", weights_only=True, map_location="cpu")
    _, held = indices(parts, "cuda")
    valid = held >= 0
    inputs = rows[:, :5].cuda()
    x = condition(features(parts, inputs, False), inputs)[held]
    frozen = {}
    for folder in models:
        config = torch.load(folder/"attention.pt", map_location="cpu", weights_only=True)["prominence"]
        net = Trajectories(config["width"], config["depth"], config["components"]).cuda().eval()
        predictions = []
        for state in config["states"]:
            net.load_state_dict(state)
            predictions.append(net(x, valid))
        frozen[folder.name] = predictions
    targets = rows.cuda()[held].masked_fill(~valid[..., None], 0)
    print("model NLLx1000 top-MAE mean-MAE diversity top-probability-percent")
    for name, outputs in frozen.items():
        stats = torch.stack([loss(targets, pred, 0)[1] for pred in outputs])
        print(name, stats.mean(0).cpu().numpy().round(2), "seed NLL", stats[:, 0].cpu().numpy().round(2))


def alternatives(root, names):
    """Compare selected trajectories on exactly the same speech clock."""
    silence = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")["vocab"]["#"]
    changes = []
    for key in sample(False):
        frames = [np.load(root/m/(key+".npy")) for m in names]
        first, second = frames
        if not np.array_equal(first[:, :8], second[:, :8]):
            raise ValueError("Different clocks")
        active = first[:, 2] != silence
        words = word_clock(first)
        values = np.stack([measurements(root/m/(key+".wav"), words, active, STEP/RATE)[FLOORS.index(85)]
                           for m in names])
        mask = (values[:, :, 3:] >= 2).all(0)
        if mask.any():
            rendered = abs(values[0, :, 1:3]-values[1, :, 1:3])[mask]
            control = abs(first[active, -3]-second[active, -3])*240/np.log(2)
            changes.append([control.mean(), rendered.mean(), (rendered > 100).mean()])
    print(root, names, "active frame change, voiced half change, fraction over 100 cents",
          np.mean(changes, axis=0).round(3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models", nargs="*", type=Path)
    cli.add_argument("--audio", type=Path)
    cli.add_argument("--pair", nargs=2, default=["k6-top", "k6-second"])
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.models:
        audit(args.models)
    if args.audio:
        alternatives(args.audio, args.pair)
