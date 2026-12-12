# SPDX-License-Identifier: GPL-3.0-only
"""Match intact punctuation-bounded reading units to their text."""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from bank import SILENCE, WORD, chunks
from build_bank import read_tier
from control_data import check
from phrase_break import lexical
from speech import TITLE_PERIOD

MARKS = ",;:.!?"
TOKEN = re.compile(WORD.pattern+r"|[,;:.!?]+")


def clauses(text, complete=False):
    """Retain the terminal mark. Never invent a sentence end on a training cut."""
    words = []
    for token in TOKEN.findall(TITLE_PERIOD.sub(r"\1", chunks(text))):
        if WORD.fullmatch(token):
            words.append(token)
        elif words:
            yield words, token[0]
            words = []
    if words and complete:
        yield words, ""


def word_features(words, mark, prev=""):
    result = []
    for i, word in enumerate(words):
        left = words[i-1] if i else ""
        right = words[i+1] if i+1 < len(words) else ""
        distance = len(words)-i-1
        features = [*lexical(left), *lexical(word), *lexical(right)]
        features += [int(m == mark) for m in MARKS]+[int(m == prev) for m in MARKS]
        features += [min(i, 16)/16, min(distance, 16)/16, i/max(1, len(words)-1),
                     int(i == 0), int(distance == 0), int(distance == 1),
                     int(words[0] in ("why", "what", "how", "where", "who", "when")),
                     int(word in ("not", "never", "only", "but", "even", "yet"))]
        result.append(features)
    return np.asarray(result, dtype=np.float32)


WIDTH = word_features(["a"], ".").shape[1]


def attach(text, starts):
    rows = []
    previous = ""
    for words, mark in clauses(text, complete=True):
        rows.extend(word_features(words, mark, previous))
        previous = mark
    if len(rows) != sum(starts):
        raise ValueError("Inconsistent word and phone counts")
    return np.stack(rows)[(np.cumsum(starts)-1).clip(min=0)]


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


STRESS_WIDTH = 12


def stress_features(words, labels, onset, positions):
    """Mark unambiguous primary nuclei and phone position within a word."""
    from bank import VOWELS
    starts = np.flatnonzero(onset)
    if len(starts) != len(words) or len(labels) != len(onset):
        raise ValueError("Inconsistent phone and word boundaries")
    result = np.zeros((len(labels), STRESS_WIDTH), dtype=np.float32)
    for word, start, stop in zip(words, starts, [*starts[1:], len(labels)], strict=True):
        while stop > start and labels[stop-1] == "#":
            stop -= 1
        vowels = [i for i in range(start, stop) if labels[i][0] in VOWELS]
        if not vowels:
            continue
        primary = positions.get((word, len(vowels)))
        anchor = vowels[primary] if primary is not None else -1
        for i in range(start, stop):
            result[i] = [i == start, i == stop-1, (i-start)/max(1, stop-start-1),
                         i in vowels, i == vowels[0], i == vowels[-1],
                         min(len(vowels), 4)/4, anchor >= 0, i == anchor,
                         anchor >= 0 and i == anchor-1, anchor >= 0 and i == anchor+1,
                         anchor >= 0 and i > anchor]
    return result
