# SPDX-License-Identifier: GPL-3.0-only
"""Match intact punctuation-bounded reading units to their text."""

from inference.frontend.clauses import MARKS, STRESS_WIDTH, TOKEN, WIDTH, attach, clauses, stress_features, word_features
import argparse
import json
from pathlib import Path
import re

import numpy as np

from inference.frontend.text import SILENCE, WORD, chunks
from training.corpus.alignment_io import read_tier
from training.corpus.control_data import check
from inference.frontend.lexical_features import lexical
from inference.frontend.lexicon import TITLE_PERIOD


def align(row, root, path):
    check(row)
    parts = list(clauses(row["text"], complete=True))
    text = [w for words, mark in parts for w in words]
    grid = root/"textgrids"/(row["id"]+".TextGrid")
    times = [(a,b,w) for a,b,w in read_tier(grid, "words") if WORD.fullmatch(w)]
    if text != [w for a,b,w in times]:
        return
    with np.load(path) as source:
        labels, onset, idx = source["labels"], source["onset"], source["idx"]
    starts = np.flatnonzero(onset)
    if len(starts) != len(times):
        return
    offset, prev = 0, ""
    for words, mark in parts:
        start = int(starts[offset])
        offset += len(words)
        stop = int(starts[offset]) if offset < len(starts) else len(onset)
        # Include the natural following pause, but avoid divvying up unmarked cuts.
        if mark and "?" not in labels[start:stop]:
            a, b = np.searchsorted(idx, [start, stop])
            if b-a >= 12:
                yield [int(a), int(b), start, stop, words, mark, prev]
        prev = mark


def prepare(root, data, output):
    rows = json.loads((root/"clips.json").read_bytes())
    matches = {}
    for row in rows:
        check(row)
        path = data/(row["id"]+".npz")
        if path.exists():
            units = list(align(row, root, path))
            if units:
                matches[row["id"]] = units
    with output.open("x") as file:
        json.dump(matches, file, separators=(",", ":"))
    print(len(matches), "clips", sum(map(len, matches.values())), "units")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    prepare(args.root, args.data, args.output)
