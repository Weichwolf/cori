#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure word level changes on common aligned passages."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def compare(rows, baseline):
    models = {}
    for row in rows:
        case = models.setdefault(row["variant"], {}).setdefault(row["case"], {})
        index = int(row["index"])
        if index in case:
            raise ValueError("Duplicate word")
        case[index] = (row["word"], float(row["body_level_error_db"]))
    cases = sorted(models[baseline])
    ref = models[baseline]
    sampled = np.random.default_rng(449).integers(len(cases), size=(10000, len(cases)))
    result = {}
    for name in [baseline, *sorted(models.keys()-{baseline})]:
        passages = models[name]
        if sorted(passages) != cases:
            raise ValueError("Incomplete comparison")
        metrics = []
        for case in cases:
            words = passages[case]
            if {i: r[0] for i, r in words.items()} != {i: r[0] for i, r in ref[case].items()}:
                raise ValueError("Mismatched word sequence")
            ids = sorted(words)
            if len(ids) < 2 or np.any(np.diff(ids) != 1):
                raise ValueError("Expected contiguous word indices")
            error = np.array([words[i][1] for i in ids])
            metrics.append([np.abs(error).mean(), np.abs(np.diff(error)).mean()])
        values = np.array(metrics)
        if name == baseline:
            parent = values
        diff = values-parent
        result[name] = dict(mean_db=values.mean(0).round(4).tolist(),
                            improved=(diff < 0).sum(0).tolist(),
                            change_ci=np.percentile(diff[sampled].mean(1), [2.5, 97.5], axis=0).T.round(4).tolist(),
                            worst_change=cases[diff[:, 1].argmax()], best_change=cases[diff[:, 1].argmin()])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alignment", type=Path)
    parser.add_argument("baseline")
    args = parser.parse_args()
    with (args.alignment/"audit/result/words.csv").open() as file:
        print(json.dumps(compare(csv.DictReader(file), args.baseline), indent=2))
