#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze baseline inventory readings in disjoint shards before measuring voice resets."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.turn_data import panel, WORK
from experiments.neural.transition_playback import freeze


def inventory():
    return {f"{name}-{part[0][0]}": (name, part, text, flags)
            for name, part, text, flags in panel(True)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--shards", type=int, default=1)
    cli.add_argument("--index", type=int, default=0)
    args = cli.parse_args()
    if not 0 <= args.index < args.shards:
        cli.error("Invalid shard")
    torch.set_num_threads(1)
    data = dict(list(inventory().items())[args.index::args.shards])
    print("passages", len(data), flush=True)
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    freeze(state, data, args.root/f"train-{args.index}")
    print("complete")
