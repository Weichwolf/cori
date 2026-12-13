#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare text-only dialog pauses with and without already buffered context."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.turn_playback import WORK, streamed, validation
from experiments.neural.turn_score import collect, report


MODELS = ("inverted", "dialogue", "buffered")


def run(root, context):
    root.mkdir()
    model = torch.load(WORK/"inverted/attention.pt", map_location="cpu", weights_only=True)
    turns = torch.load(context/"attention.pt", map_location="cpu", weights_only=True)["turns"]
    models = root/"models"
    models.mkdir()
    panel = validation()
    for name in MODELS:
        state = model if name == "inverted" else dict(
            model, turns=dict(turns, dialogue=True, buffered=name == "buffered"))
        checkpoint = models/name
        checkpoint.mkdir()
        torch.save(state, checkpoint/"attention.pt")
        streamed(state, panel, root/name)
        print("frozen", name, len(panel), flush=True)
    rows = collect(root, MODELS)
    report(rows, MODELS)
    (root/"scores.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("context", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.context)
