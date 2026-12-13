#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze the text-only reader for all within-sentence repeated openings."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.paragraph_playback import WORK, records, freeze
from inference.models.reading_parallel import openings


def panel(training):
    return {f"{n}-{g[0][0]}": (n, g, t.replace("”?", "?”").replace("”!", "!”"), q)
            for n, g, t, q in records(WORK/"dash-joins", transitions=True, training=training)
            if list(openings(t))}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--models", type=Path, nargs="+")
    args = cli.parse_args()
    torch.set_num_threads(1)
    data = panel(not args.models)
    print("passages", len(data), "boundaries", sum(len(list(openings(t))) for _, _, t, _ in data.values()), flush=True)
    args.folder.mkdir()
    for model in args.models or [WORK/"inverted"]:
        state = torch.load(model/"attention.pt", weights_only=True, map_location="cpu")
        freeze(state, data, args.folder/model.name)
        print("frozen", model, flush=True)
