#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Add edge vowel and pitch targets to the inventory comma training cache."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.rhythm_data import WORK, records, training
from inference.frontend.text import VOWELS


def edge_targets(name, group):
    training(name)
    with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as ref:
        a, b = group[0][0], group[-1][1]
        i, j = group[0][2], group[-1][3]
        labels = ref["labels"][i:j]
        idx = ref["idx"][a:b]-i
        words = ref["onset"][i:j].cumsum()-1
        pitch = ref["f0"][a:b]
    lengths = np.bincount(idx, minlength=len(labels))
    vowels = np.array([s[0] in VOWELS for s in labels])
    end = 0
    for row in group[:-1]:
        end += len(row[4])
        if row[5] != ",":
            continue
        values, hz = [], []
        for word, side in ((end-1, -1), (end, 0)):
            ids = np.flatnonzero((words == word) & vowels & (lengths > 0))
            if not len(ids):
                values.append(np.nan)
                hz.append(np.nan)
                continue
            k = ids[side]
            voiced = pitch[(idx == k) & (pitch > 0)]
            values.append(np.log(lengths[k]/8))
            hz.append(np.median(voiced) if len(voiced) >= 2 else np.nan)
        yield [*values, 5*np.log(hz[1]/hz[0])]


def prepare(cache, output):
    data = torch.load(cache, weights_only=True, map_location="cpu")
    passages = list(records(WORK/"dash-joins", training=True, transitions=True))
    targets = []
    for shard in range(2):
        for name, group, _, _ in passages[shard::2]:
            if not any(r[5] == "," for r in group[:-1]):
                continue
            for y in edge_targets(name, group):
                if name != data["clips"][len(targets)]:
                    raise ValueError("Comma cache mismatch")
                targets.append(y)
    aux = torch.tensor(targets, dtype=torch.float32)
    if aux.shape != data["target"].shape:
        raise ValueError("Missing targets")
    print("valid", aux.isfinite().sum(0))
    torch.save(dict(data, aux=aux), output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    prepare(args.cache, args.output)
