#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure the effect of swapping prior clauses while holding the word clock fixed."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.history_trials import History, load


@torch.inference_mode()
def probe(data, folder):
    cfg = torch.load(folder/"attention.pt", weights_only=True, map_location="cpu")["prominence"]
    net = History(cfg["width"], cfg["contextual"]).cuda().eval()
    ids = torch.where(data["split"] == 2)[0]
    words = data["words"][ids]
    groups = data["groups"][ids]
    clauses = data["clauses"][words]
    pooled = data["pooled"][groups]
    x = data["x"][words]
    outputs = []
    for weights in cfg["states"]:
        net.load_state_dict(weights)
        net.contextual = cfg["contextual"]
        actual = net(x, pooled, clauses)[0]
        net.contextual = False
        reset = net(x, pooled, clauses)[0]
        # Each clause receives the preceding state from another passage of
        # sufficient length. Never change the current summary or word features.
        swapped = reset.clone()
        if cfg["contextual"]:
            summary = net.pool(pooled)
            memory = net.memory(summary)[0]
            for i in range(1, groups.size(1)):
                subset = torch.where(groups[:, i] >= 0)[0]
                state = memory[subset.roll(1), i-1][None]
                h = net.memory(summary[subset, i:i+1], state)[0]
                a, b = torch.where((clauses[subset] == i) & (words[subset] >= 0))
                swapped[subset[a], b] = net.head(net.local(x[subset[a], b])+h[a, 0]).tanh()
        outputs.append(torch.stack([actual, reset, swapped]))
    actual, reset, swapped = torch.stack(outputs).mean(0)
    valid = (words >= 0) & (clauses > 0)
    rows = data["rows"][words[valid]]
    if torch.any(rows[:, 5:] != 0):
        raise ValueError("Probe expects target-free held features")
    for label, other in (("reset", reset), ("swap", swapped)):
        change = (actual[valid]-other[valid]).abs()
        cents = 173.12*change[:, 1:][rows[:, 3:5] >= 2]
        ms = rows[:, 0]
        dt = (ms*(.2*actual[valid][:, 0]).exp()-ms*(.2*other[valid][:, 0]).exp()).abs()
        def stats(v):
            return [round(float(x), 3) for x in v.quantile(v.new_tensor([.5, .9, .99]))]
        print(folder.name, label, len(ms), len(cents), "ms", stats(dt), "cents", stats(cents))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("models", type=Path, nargs="+")
    args = cli.parse_args()
    torch.set_num_threads(1)
    data = load(args.cache)
    for model in args.models:
        probe(data, model)
