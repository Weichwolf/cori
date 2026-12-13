#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Decompose time around punctuation into aligned speech and internal gaps."""

from collections import defaultdict
from pathlib import Path
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.cadence_data import sample


def panel(folder, remainder):
    pace = json.loads((folder/"pace.json").read_text())
    pauses, words = defaultdict(list), defaultdict(list)
    for row in pace["pauses"]:
        pauses[row["key"]].append(row)
    for row in pace["words"]:
        words[row["key"]].append(row)
    for key, (_, parts, _, _) in sample(False, remainder).items():
        tokens = [w for row in parts for w in row[4]]
        if tokens != [w["word"] for w in words[key]] or len(pauses[key]) != len(parts)-1:
            raise ValueError("Inconsistent text panel")
        errors = np.array([w["word_ms"]["inverted"] for w in words[key]])
        ends = np.cumsum([len(r[4]) for r in parts])
        for i, pause in enumerate(pauses[key]):
            j = ends[i]
            if pause["word"] != tokens[j-1] or pause["mark"] != parts[i][5]:
                raise ValueError("Inconsistent boundary")
            if pause["mark"] != ",":
                continue
            short = i+2 < len(parts) and parts[i+1][5] == "," and len(parts[i+1][4]) <= 3
            yield dict(key=key, short=short, word=tokens[j-1], left=errors[j-1],
                       right=errors[j], gap=pause["predicted"]-pause["actual"],
                       predicted=pause["predicted"], actual=pause["actual"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    all_rows = list(panel(args.root/"full", False))+list(panel(args.root/"confirm", True))
    for name, subset in (("all", all_rows), ("before short unit", [r for r in all_rows if r["short"]]),
                         ("under 50 ms", [r for r in all_rows if r["actual"] < 50]),
                         ("at least 250 ms", [r for r in all_rows if r["actual"] >= 250]),
                         ("05-0012-4", [r for r in all_rows if r["key"] == "05-0012-4"])):
        x = np.array([[r[k] for k in ("left", "gap", "right")] for r in subset])
        print(name, len(x), "signed ms", x.mean(0).round(1), "MAE", abs(x).mean(0).round(1),
              "three-part MAE", round(abs(x.sum(1)).mean(), 1))
        if name == "05-0012-4":
            print(x.round(1))
