#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare timing by consonant family across the same matched pronunciations."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.archive.measure_phone_duration import aligned
from experiments.archive.phone_envelope import family


def measure(runs):
    groups = defaultdict(list)
    for key,(reference,_) in runs[0].items():
        if any(run[key][0]!=reference for run in runs):
            raise ValueError("Mismatched reference intervals")
        labels = [p for p,_ in reference]
        if not labels or not all(labels):
            continue
        played = [run[key][1] for run in runs]
        if any([p for p,_ in row]!=labels for row in played):
            continue
        for i,(label,length) in enumerate(reference):
            groups[family(label)].append([row[i][1]-length for row in played])
    return groups


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",nargs="+",type=Path)
    args = parser.parse_args()
    runs = [aligned(path) for path in args.runs]
    if not runs[0] or any(r.keys()!=runs[0].keys() for r in runs):
        raise ValueError("Expected the same words in every run")
    print("Phone family, count, mean signed and absolute errors (ms), in run order")
    for key,rows in sorted(measure(runs).items()):
        print(key,len(rows),np.mean(rows,axis=0).round(2),np.mean(np.abs(rows),axis=0).round(2))
