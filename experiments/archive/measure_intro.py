#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Count candidate introduction breaks against aligned inventory word pairs."""

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.archive.breath_group import introductory_boundary
from experiments.archive.clause_syntax import parser
from experiments.archive.phrase_break import observations


def measure(root,parse):
    @lru_cache(maxsize=128)
    def candidate(words):
        return introductory_boundary(words,parse)

    def selected(words,i):
        return candidate(tuple(words))==i

    groups = defaultdict(list)
    for track,match,gap in observations(root,all_books=True,extract=selected):
        if match:
            groups[track//100].append(gap)
    return groups


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("corpus",type=Path)
    cli.add_argument("grammar",type=Path)
    args = cli.parse_args()
    groups = measure(args.corpus,parser(args.grammar))
    print("Book, candidates, gaps >=120 ms, gaps <=35 ms, median gap, MAE for 0/120/250 ms")
    for book,values in sorted(groups.items()):
        gaps = np.array(values)
        errors = abs(gaps[:,None]-[0,120,250]).mean(0)
        print(book,len(gaps),sum(gaps>=120),sum(gaps<=35),np.median(gaps),errors.round(1))
