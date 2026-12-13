#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze whole passages containing questions and exclamations."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.paragraph_playback import WORK, records, freeze


def panel(training):
    return {f"{n}-{g[0][0]}": (n, g, t, q)
            for n, g, t, q in records(WORK/"dash-joins", expressive=True, training=training)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--models", type=Path, nargs="+")
    args = cli.parse_args()
    torch.set_num_threads(1)
    data = panel(not args.models)
    print("passages", len(data), flush=True)
    args.folder.mkdir()
    for model in args.models or [WORK/"cadence-joint/ending"]:
        state = torch.load(model/"attention.pt", weights_only=True, map_location="cpu")
        freeze(state, data, args.folder/model.name)
        print("frozen", model, flush=True)
