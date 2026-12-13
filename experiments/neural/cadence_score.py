#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Score matched validation words and bootstrap paired passage errors."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.cadence_trials import sample, targets, WORK
from experiments.neural.transition_playback import paired
from inference.models.reading_prominence import sentence_lengths

FIELDS = ("log_duration", "early_cents", "late_cents", "level_db")


def collect(folder, models, remainder=False, *, all_words=False):
    silence = torch.load(WORK/"layout/attention.pt", weights_only=True, map_location="cpu")["vocab"]["#"]
    rows = []
    panel = sample(False, remainder)
    for key in panel:
        for model in models:
            if not all((folder/model/(key+ext)).exists() for ext in (".wav", ".npy")):
                raise ValueError("Incomplete frozen panel")
    for key, record in panel.items():
        tokens = [w for r in record[1] for w in r[4]]
        previous = ""
        parts = []
        for row in record[1]:
            parts.append((row[4], row[5], previous))
            previous = row[5]
        long = [n >= 18 for n in sentence_lengths(parts) for _ in range(n)]
        data = [targets(folder/m, key, record, silence, False) for m in models]
        x = data[0][0]
        valid = np.logical_and.reduce([m for _, _, m in data])
        if any(not np.array_equal(x, other) for other, _, _ in data):
            raise ValueError("Different pause locations")
        starts = set(np.cumsum([0]+sentence_lengths(parts)))
        indices = range(len(tokens)) if all_words else np.flatnonzero(x[:, -2:].any(1))
        for i in indices:
            row = dict(key=key, word=tokens[i], index=int(i), long=long[i], before=bool(x[i, -1]))
            for j, field in enumerate(FIELDS):
                row[field] = {model: float(y[i, j]) for model, (_, y, _) in zip(models, data)} if valid[i, j] else {}
            if all_words:
                row["tempo_change"] = {} if i in starts else {
                    model: float(y[i, 0]-y[i-1, 0]) for model, (_, y, _) in zip(models, data)}
            rows.append(row)
    return rows


def report(rows, models):
    fields = FIELDS+("tempo_change",) if "tempo_change" in rows[0] else FIELDS
    for field in fields:
        for label, group in (("all", rows), ("short", [r for r in rows if not r["long"]]),
                             ("long", [r for r in rows if r["long"]]),
                             ("before", [r for r in rows if r["before"]])):
            group = [r for r in group if r[field]]
            if not group:
                continue
            errors = np.array([[abs(r[field][m]) for m in models] for r in group])
            print(field, label, len(group), errors.mean(0).round(4),
                  [paired(group, field, models[0], m) for m in models[1:]])
            if label == "all":
                for i in range(1, len(models)):
                    delta = errors[:, i]-errors[:, 0]
                    for k in (delta.argmin(), delta.argmax()):
                        print(models[i], group[k]["key"], group[k]["word"], errors[k].round(3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("models", nargs="+")
    cli.add_argument("--remainder", action="store_true")
    cli.add_argument("--all-words", action="store_true", help="Include words away from pauses and tempo changes")
    args = cli.parse_args()
    rows = collect(args.folder, args.models, args.remainder, all_words=args.all_words)
    (args.folder/"scores.json").write_text(json.dumps(rows, indent=2))
    report(rows, args.models)
