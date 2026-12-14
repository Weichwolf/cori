# SPDX-License-Identifier: GPL-3.0-only
"""Measure period gaps within exact catalogue sentence sequences on fitting tracks."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from inference.frontend.clauses import clauses
from inference.models.reading_dialogue import quoted
from inference.models.reading_paragraphs import offsets
from training.corpus.control_data import check


def periods(text, units):
    if list(clauses(text, complete=True)) != [(u[4], u[5]) for u in units]:
        return
    flags, _ = quoted(text)
    borders = offsets(text)
    starts = np.cumsum([0]+[len(u[4]) for u in units])
    if len(flags) != starts[-1]:
        return
    first = 0
    for i, (a, b) in enumerate(zip(units, units[1:]), 1):
        if a[5] not in (".", "?", "!"):
            continue
        boundary = starts[i]
        prior = flags[first:boundary]
        first = boundary
        if a[5] != "." or boundary in borders or a[1] != b[0] or a[3] != b[2]:
            continue
        if not flags[boundary]:
            kind = "narration"
        elif all(prior):
            kind = "quoted"
        elif any(prior):
            kind = "mixed"
        else:
            kind = "opening"
        yield kind, a[0], b[0], b[1]


def measure(root):
    units = json.loads((root/"clause-units.json").read_bytes())
    for row in json.loads((root/"dialogue.json").read_bytes()):
        check(row)
        if row["track"] % 5 in (2, 3):
            continue
        key = row["id"]
        pairs = list(periods(row["text"], units.get(key, [])))
        if not pairs:
            continue
        with np.load(root/"control-all"/f"{key}.npz") as data:
            speech = data["labels"][data["idx"]] != "#"
        for kind, a, b, c in pairs:
            left = np.flatnonzero(speech[a:b])
            right = np.flatnonzero(speech[b:c])
            if len(left) and len(right):
                yield kind, int(10*(b+right[0]-a-left[-1]-1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    sources = parser.parse_args().sources
    for book in ("moving-pictures", "secret-agent-v2", "seacole"):
        groups = defaultdict(list)
        for kind, gap in measure(sources/book/"inventory"):
            groups[kind].append(gap)
        for kind, values in groups.items():
            print(book, kind, len(values), np.percentile(values, [25, 50, 75]))
