#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare reporting level relative to the final words inside a quotation."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.relative_levels import WORK, records, energies
from inference.models.reading_relative import spans


def score(folder, models):
    work = WORK/"dash-joins"
    silence = torch.load(WORK/"cadence-joint/ending/attention.pt", map_location="cpu",
                         weights_only=True)["vocab"]["#"]
    rows = []
    for key, record in records(work, True).items():
        for start, k, end, _ in spans(record[2], inverted=True):
            def change(x):
                return x[k:end].mean()-x[start:k].mean()
            values = []
            for m in models:
                pred, ref = energies(work, record, folder/m, key, silence)
                values.append(change(pred))
            print(key, "reference and models", np.round([change(ref), *values], 2))
            rows.append(np.abs(np.array(values)-change(ref)))
    print(len(rows), "MAE dB", np.mean(rows, 0).round(2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("models", nargs="+")
    args = cli.parse_args()
    score(args.folder, args.models)
