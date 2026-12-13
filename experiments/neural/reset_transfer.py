#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare estimated gap errors with prior held-book predictions on the same seams."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.reset_trials import MODES, SCALE
from inference.models.vocoder import RATE, STEP


def report(root, previous):
    earlier = json.loads(previous.read_bytes())
    rows = json.loads((root/"targets.json").read_bytes())
    hop = 1000*STEP/RATE
    errors = []
    for r, t in zip(earlier, rows, strict=True):
        base, context = (r["error"][m] for m in ("inverted", "context"))
        if r["key"] != t["name"] or not np.isclose(base, -t["delta"][0]):
            raise ValueError("Mismatched transfer predictions")
        blend = round((r["actual"]+.5*(base+context))/hop)*hop-r["actual"]
        errors.append([base, context, blend])
    books = np.array([r["book"] for r in earlier])
    base = np.array(errors)
    columns = [base]
    for mode in MODES:
        shift = torch.load(root/mode/"transfer.pt", weights_only=True)[:, 0].numpy()*SCALE[0]
        columns.append(base[:, :1]+shift[:, None])
    scores = np.abs(np.column_stack(columns))
    print("book n inverted context blend", *MODES)
    for book in [*np.unique(books), "all"]:
        subset = scores if book == "all" else scores[books == book]
        print(book, len(subset), subset.mean(0).round(2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("previous", type=Path)
    args = cli.parse_args()
    report(args.root, args.previous)
