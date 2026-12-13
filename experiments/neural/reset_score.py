#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare pitch and intensity resets at common boundaries in frozen recordings."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.turn_score import collect, validation, WORK, spans, paired, report
from experiments.neural.reset_targets import acoustic, original, change, locations


def evaluate(root, models, floor=85):
    # collect verifies the complete panel before any target is opened.
    rows = collect(root, models)
    lookup = {(r["key"], r["at"]): r for r in rows}
    silence = torch.load(WORK/"inverted/attention.pt", map_location="cpu", weights_only=True)["vocab"]["#"]
    for key, (name, part, text, _) in validation().items():
        data = [original(name, part)]+[spans(root/m, key, silence) for m in models]
        obs = [acoustic(d, floor) for d in data]
        for left, at, right, cues in locations(text):
            row = lookup[key, at]
            row["return"] = bool(cues[4] and not cues[5])
            row["quick"] = bool(row["target"]["ms"] < 500 and right-at <= 4)
            values = np.stack([change(d, a, left, at, right) for d, a in zip(data, obs)])
            for j, field in enumerate(("pitch", "level"), 1):
                row[field] = {}
                if np.isfinite(values[:, j]).all():
                    row["target"][field] = float(values[0, j])
                    row[field] = dict(zip(models, (values[1:, j]-values[0, j]).tolist()))
    return rows


def compare(rows, models):
    for category in ("all", "return", "quick", "change", "paragraph"):
        subset = [r for r in rows if category == "all" or r[category]]
        for field in ("ms", "quiet30", "pitch", "level"):
            valid = [r for r in subset if r[field]]
            if not valid:
                continue
            errors = np.array([[r[field][m] for m in models] for r in valid])
            print(category, field, len(valid), "MAE", abs(errors).mean(0).round(3),
                  "bias", errors.mean(0).round(3))
            if category == "all":
                print([paired(valid, field, models[0], m) for m in models[1:]])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("models", nargs="+")
    cli.add_argument("--floor", type=int, default=85, help="Praat pitch floor in Hz")
    args = cli.parse_args()
    scores = evaluate(args.root, args.models, args.floor)
    filename = "reset.json" if args.floor == 85 else f"reset-{args.floor}.json"
    (args.root/filename).write_text(json.dumps(scores, allow_nan=False, indent=2))
    report(scores, args.models)
    compare(scores, args.models)
