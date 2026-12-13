#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Report chapter speed variation and paired errors in frozen rhythm trials."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.rhythm_data import training, WORK, VALID
from experiments.neural.transition_playback import paired


def audit(root):
    chapters = defaultdict(list)
    for path in (root/"data-0.pt", root/"data-1.pt", root/"singles.pt"):
        for name, group, x in torch.load(path, map_location="cpu", weights_only=True):
            training(name)
            chapters[int(name.split("-")[0])].extend((x[:, 0]-x[:, 5]).tolist())
    units = json.loads((WORK/"dash-joins/clause-units.json").read_bytes())
    expected = defaultdict(int)
    for name, rows in units.items():
        track = int(name.split("-")[0])
        if track not in VALID:
            training(name)
            expected[track] += sum(len(r[4]) for r in rows)
    if {k: len(v) for k, v in chapters.items()} != dict(expected):
        raise ValueError("Incomplete chapter inventory")
    print("chapters", len(chapters), "chapter holdout", sum(t%5 == 2 for t in chapters))
    for book in range(4):
        bias = [np.mean(v) for t, v in chapters.items() if t//100 == book]
        print(book, len(bias), np.percentile(bias, [0, 25, 50, 75, 100]).round(2))
    for kind in ("full", "stream", "confirm"):
        data = json.loads((root/kind/"pace.json").read_bytes())
        names = list(data["words"][0]["word_ms"])
        print(kind, names)
        for t in sorted(VALID):
            rows = [r for r in data["words"] if int(r["key"].split("-")[0]) == t]
            errors = np.array([[r["word_ms"][m] for m in names] for r in rows])
            print("track", t, len(rows), "bias", errors.mean(0).round(2), "MAE", abs(errors).mean(0).round(2))
        for field in ("word_ms", "tempo_change", "phrase_ms"):
            rows = data["clauses" if field == "phrase_ms" else "words"]
            if field == "tempo_change":
                for r in rows:
                    r[field] = {m: v*1000 for m, v in r[field].items()}
            print(field, "joint vs split", paired(rows, field, "split", "joint"))
            if field == "phrase_ms":
                order = sorted(rows, key=lambda r: abs(r[field]["joint"])-abs(r[field]["inverted"]))
                for r in (order[0], order[-1]):
                    print(r["key"], r[field]["inverted"], r[field]["joint"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    audit(cli.parse_args().root)
