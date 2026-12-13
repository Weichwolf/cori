#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure unpunctuated blank lines within complete training units."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.neural.phrasing_data import check, WORK, VALID
from inference.frontend.clauses import clauses
from inference.models.reading_paragraphs import offsets, unmarked


def collect(work, held=False):
    units = json.loads((work/"clause-units.json").read_bytes())
    for row in json.loads((work/"four-books/clips.json").read_bytes()):
        check(row)
        name, text = row["id"], row["text"]
        if (row["track"] in VALID) != held or name not in units:
            continue
        breaks = offsets(text)
        if not breaks:
            continue
        tokens = list(clauses(text, complete=True))
        cursor = pos = 0
        with np.load(work/"control-all"/(name+".npz")) as d:
            idx, onset, labels = d["idx"],d["onset"],d["labels"]
        for a,_,i,j,words,mark,_ in units[name]:
            while tokens[cursor] != (words,mark):
                pos += len(tokens[cursor][0])
                cursor += 1
            for n in sorted(breaks):
                if pos < n < pos+len(words):
                    k = np.flatnonzero(onset[i:j])[n-pos]+i-1
                    gap = int((idx == k).sum()*10) if labels[k] == "#" else 0
                    yield name, a, n-pos, gap, words, mark, unmarked(text, {2:2, 3:3})[n]
            pos += len(words)
            cursor += 1


if __name__ == "__main__":
    import argparse
    import torch
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    data = list(collect(WORK/"dash-joins"))
    config = {}
    for group in (2, 3):
        gaps = [r[3] for r in data if r[-1] == group]
        print(group,len(gaps),np.percentile(gaps,[0,10,25,50,75,90,100]))
        config[group] = int(np.median(gaps))
    state = torch.load(WORK/"paragraph/32/attention.pt", map_location="cpu", weights_only=True)
    args.output.mkdir()
    torch.save(dict(state, paragraphs=dict(state["paragraphs"],layout=config)),args.output/"attention.pt")
