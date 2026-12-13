#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze multi-clause readings for joint timing, pitch and level corrections."""

import argparse
import hashlib
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.paragraph_playback import WORK, records, freeze


def sample(training, remainder=False):
    rows = {f"{n}-{g[0][0]}": (n, g, t, q)
            for n, g, t, q in records(WORK/"dash-joins", transitions=True, training=training)}
    keys = sorted(rows, key=lambda k: hashlib.sha256(k.encode()).digest())
    if training and remainder:
        raise ValueError("Remainder is for validation only")
    selected = keys[64:] if remainder else keys[:384 if training else 64]
    return {k: rows[k] for k in selected}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--models", type=Path, nargs="+")
    cli.add_argument("--remainder", action="store_true")
    cli.add_argument("--stream", action="store_true", help="Freeze incremental development readings")
    args = cli.parse_args()
    render = freeze
    if args.stream:
        if not args.models:
            cli.error("Streaming requires explicit development models")
        from experiments.neural.turn_playback import streamed
        render = streamed
    torch.set_num_threads(1)
    data = sample(not args.models, args.remainder)
    print("passages", len(data), flush=True)
    args.folder.mkdir()
    for model in args.models or [WORK/"layout"]:
        state = torch.load(model/"attention.pt", weights_only=True, map_location="cpu")
        render(state, data, args.folder/model.name)
        print("frozen", model, flush=True)
