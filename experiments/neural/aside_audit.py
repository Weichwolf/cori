#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure the deployed average and frame rounding on the held-out timing split."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.aside_trials import Aside, correct, metrics, subset
from inference.models.reading_asides import HOP


@torch.inference_mode()
def audit(cache, runs):
    x, base, phones, target, slots = subset(torch.load(cache, weights_only=True, map_location="cpu"), 2)
    print(len(base), "baseline", metrics(base, target, phones).cpu().numpy().round(2))
    for run in runs:
        for mode in ("whole", "speech", "parts"):
            state = torch.load(run/mode/"attention.pt", weights_only=True, map_location="cpu")["asides"]
            net = Aside(state["size"]).cuda().eval()
            raw = []
            for weights in state["states"]:
                net.load_state_dict(weights)
                raw.append(net(x, base, phones))
            single = torch.stack([metrics(correct(r, base, phones, slots, mode), target, phones)
                                  for r in raw]).mean(0)
            pred = correct(torch.stack(raw).mean(0), base, phones, slots, mode)
            unchanged = ((pred-base).abs() < HOP/2).all(1).sum()
            print(run, mode, "mean single", single.cpu().numpy().round(2),
                  "ensemble", metrics(pred, target, phones).cpu().numpy().round(2),
                  "unchanged", int(unchanged))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("runs", type=Path, nargs="+")
    args = cli.parse_args()
    audit(args.cache, args.runs)
