#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Cache contextual features for complete training turns."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.register_data import VALID, check
from inference.models.reading_modes import describe, encode, layout


def features(rows):
    inputs = []
    for row in rows:
        track = int(row["name"].split("-")[0])
        check(dict(id=row["name"], track=track, role="inventory"))
        if track in VALID:
            raise ValueError("Training inventory only")
        inputs.append(describe(layout(row["text"]), row["turn"]))
    order = sorted(range(len(inputs)), key=lambda i: len(inputs[i][1]))
    result = []
    for a in range(0, len(order), 32):
        result.append(encode([inputs[i] for i in order[a:a+32]], "cuda").cpu())
    return torch.cat(result)[torch.tensor(order).argsort()]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    root = cli.parse_args().root
    torch.set_num_threads(1)
    rows = json.loads((root/"data.json").read_bytes())
    x = features(rows)
    print(x.shape, x[:, :23].sum(0))
    torch.save(x, root/"features.pt")
