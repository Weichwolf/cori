#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Recover an upper-tail pitch target for each training speaker turn."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.upper_data import WORK, check, VALID, track, VOWELS
from experiments.neural.register_features import features


def labels(rows):
    previous = None
    result = []
    for row in rows:
        name = row["name"]
        if name != previous:
            chapter = int(name.split("-")[0])
            check(dict(track=chapter, id=name, role="inventory"))
            if chapter in VALID:
                raise ValueError("Training inventory only")
            with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as d:
                idx = d["idx"]
                vowel = np.array([p[0] in VOWELS for p in d["labels"][idx]])
                hz = track(d["x"], 16000, (np.arange(len(idx))+.5)*.01, 620)
            previous = name
        cut = slice(row["start"], row["end"])
        v = hz[cut][vowel[cut] & (hz[cut] > 0)]
        result.append(np.percentile(v, [50, 90]) if len(v) >= 6 else np.full(2, np.nan))
    return torch.tensor(np.stack(result), dtype=torch.float32)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("register", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    rows = json.loads((args.register/"data.json").read_bytes())
    x = features(rows)
    print("encoded", len(x), flush=True)
    y = labels(rows)
    folds = torch.tensor([int(r["name"].split("-")[0])%5 for r in rows])
    print("usable", y.isfinite().sum(0), "above 420", (y > 420).sum(0))
    torch.save((x, y, folds), args.root/"pitch.pt")
