# SPDX-License-Identifier: GPL-3.0-only
"""Compare neighbouring quoted sentences within and across printed paragraphs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np

from inference.frontend.clauses import clauses
from inference.frontend.text import WORD, chunks
from inference.models.reading_dialogue import quote_structure
from training.corpus.control_data import check


def connections(text, units):
    """Require exact clause coverage, adjacent clocks and quoted words on both sides."""
    parts = list(clauses(text, complete=True))
    if parts != [(u[4], u[5]) for u in units]:
        return
    flags, _, reopened = quote_structure(text)
    starts = np.cumsum([0]+[len(w) for w, _ in parts])
    if len(flags) != starts[-1]:
        return
    borders = {len(WORD.findall(chunks(text[:m.start()]))) for m in re.finditer(r"\n[ \t]*\n", text)}
    for i, (left, right) in enumerate(zip(units, units[1:]), 1):
        if left[1] != right[0] or left[3] != right[2] or left[5] not in (".", "?", "!"):
            continue
        if not all(flags[starts[i-1]:starts[i+1]]) or min(len(left[4]), len(right[4])) < 2:
            continue
        if any(starts[i-1] < j < starts[i+1] and j != starts[i] for j in reopened | borders):
            continue
        kind = "paragraph" if starts[i] in borders else "reopened" if starts[i] in reopened else "continuous"
        yield kind, left[:2], right[:2]


def measure(root):
    rows = json.loads((root/"dialogue.json").read_bytes())
    units = json.loads((root/"clause-units.json").read_bytes())
    groups = defaultdict(list)
    for row in rows:
        check(row)
        if row["track"]%5 in (2, 3):
            continue
        name = row["id"]
        pairs = list(connections(row["text"], units.get(name, [])))
        if not pairs:
            continue
        with np.load(root/"control-all"/f"{name}.npz") as f:
            hz = f["f0"]
            speech = (f["labels"][f["idx"]] != "#") & (hz > 0)
        for kind, left, right in pairs:
            values = [hz[a:b][speech[a:b]] for a, b in (left, right)]
            if min(map(len, values)) >= 8:
                groups[kind].append([1200*np.log2(np.median(v)/194) for v in values])
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogue", type=Path)
    combined = defaultdict(list)
    root = parser.parse_args().catalogue
    for book in ("secret-agent-v2", "seacole", "moving-pictures"):
        for kind, values in measure(root/book/"inventory").items():
            print(book, kind, len(values))
            combined[kind].extend(values)
    for kind, values in combined.items():
        a, b = np.array(values).T
        print(kind, len(a), "median absolute jump", np.median(abs(b-a)).round(1),
              "correlation", np.corrcoef(a, b)[0, 1].round(3))
