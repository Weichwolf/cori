#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze text-only dialogue and narration for sentence style experiments."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.relative_levels import records, WORK
from experiments.neural.transition_playback import freeze


def dialogue_records(work, held):
    from experiments.neural.paragraph_playback import records as passages
    return {f"{name}-{part[0][0]}": (name, part, text.replace("”?", "?”").replace("”!", "!”"), q)
            for name, part, text, q in passages(work, training=not held, dialogue=True)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--models", type=Path, nargs="+")
    cli.add_argument("--layout", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    data = (dialogue_records if args.layout else records)(WORK/"dash-joins", bool(args.models))
    print("passages", len(data), flush=True)
    args.folder.mkdir()
    for model in args.models or [WORK/"inverted"]:
        state = torch.load(model/"attention.pt", weights_only=True, map_location="cpu")
        freeze(state, data, args.folder/model.name)
        print("frozen", model, flush=True)
