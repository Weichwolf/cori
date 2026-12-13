#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Summarize aligned gap errors separately for printed punctuation."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK
from inference.models.reading_gaps import boundaries


def scores(labels, rows):
    by_mark = defaultdict(list)
    for row in rows:
        mark = labels[row["case"]].get(int(row["index"]))
        if mark:
            by_mark[row["variant"], mark].append((float(row["reference_gap_ms"]),
                                                  float(row["generated_gap_ms"])))
    for key, values in sorted(by_mark.items()):
        actual, generated = np.asarray(values).T
        error = np.abs(generated-actual)
        yield (*key, len(error), round(float(error.mean()), 2),
               *np.percentile(error, [50, 90]).round(2),
               int(((actual <= 35) & (generated > 35)).sum()),
               int(((actual > 35) & (generated <= 35)).sum()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--scripts", type=Path, default=WORK/"hard20-wide/synth/cori")
    args = cli.parse_args()
    labels = {p.name.split("--")[0]: {i: mark for i, mark, _ in boundaries(p.read_text())}
              for p in args.scripts.glob("06-*--python.lab")}
    with (args.run/"audit/result/words.csv").open() as file:
        print("variant mark count MAE median P90 added missed")
        for row in scores(labels, csv.DictReader(file)):
            print(*row)
