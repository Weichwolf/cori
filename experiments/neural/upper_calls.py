#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Render three intensity choices for projected speech on the same reader."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.upper_data import WORK, VOWELS
from experiments.neural.register_render import freeze, subset


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    root = cli.parse_args().root
    torch.set_num_threads(1)
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    panel = subset(4)
    freeze(state, panel, root/"base")
    state["upper"] = torch.load(root/"large-771.pt", weights_only=True)
    config = torch.load(root/"pitch-791.pt", weights_only=True)
    config["vowels"] = [v for k, v in state["vocab"].items() if k[0] in VOWELS]
    config["silence"] = state["vocab"]["#"]
    for index, name in enumerate(("median", "upper", "strong")):
        state["projection"] = dict(config, quantile=index)
        freeze(state, panel, root/name)
        torch.save(state, root/name/"attention.pt")
        print("frozen", name, len(panel), flush=True)
