#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Estimate gains for verb-first attributions on frozen training readings."""

import argparse
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.relative_trials import WORK, examples, fit


def run(folder, output):
    parent = torch.load(WORK/"cadence-joint/ending/attention.pt", weights_only=True, map_location="cpu")
    data = examples(folder, parent["vocab"]["#"], inverted=True)
    print("examples, inner", len(data), int(data[:, 8].sum()), "mean corrections",
          data[:, 10:12].mean(0).tolist(), flush=True)
    trials = []
    seeds = range(521, 525)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for width in (4, 16, 64):
        curves = [fit(data, width, seed, False, True)[0] for seed in seeds]
        scores = torch.stack(curves).mean(0)[:, 1].tolist()
        print(width, [round(s, 3) for s in scores], flush=True)
        trials.extend((s, width, step) for s, step in zip(scores, (0, 10, 25, 50, 100)))
    _, width, steps = min(trials)
    states = [fit(data, width, seed, True, True, steps)[1] for seed in seeds]
    print("selected", width, steps, round(time.perf_counter()-start, 2),
          round(torch.cuda.max_memory_allocated()/2**20, 2))
    config = dict(width=width, steps=steps, states=states)
    output.mkdir()
    torch.save(dict(parent, relative=dict(parent["relative"], inverted=config)), output/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    torch.set_num_threads(1)
    args = cli.parse_args()
    run(args.folder, args.output)
