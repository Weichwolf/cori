#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure natural duration choices for complete words in inventory chapters."""

import argparse
from bisect import bisect_left
from collections import defaultdict
import json
from pathlib import Path

from experiments.archive.bank import RATE
from inference.frontend.text import SILENCE, WORD, phone
from training.corpus.alignment_io import read_tier
from experiments.archive.phone_envelope import RESERVED


def aligned(words, phones):
    centres = [(a+b)/2 for a,b,label in phones]
    for a,b,w in words:
        if not WORD.fullmatch(w):
            continue
        i,j = bisect_left(centres,a),bisect_left(centres,b)
        if j-i < 3:
            continue
        labels = tuple(phone(p) for _,_,p in phones[i:j])
        if not all(labels) or SILENCE in labels:
            continue
        yield w, labels, centres[i], centres[j-1], b-a


def inventory(corpus):
    rows = json.loads((corpus/"clips.json").read_bytes())
    if not rows or any(r["role"] != "inventory" or r["track"] in RESERVED for r in rows):
        raise ValueError("Expected inventory chapters only")
    for row in rows:
        path = corpus/"textgrids"/(row["id"]+".TextGrid")
        for word, labels, a, b, seconds in aligned(read_tier(path,"words"), read_tier(path,"phones")):
            start, stop = (round((row["offset_seconds"]+t)*RATE) for t in (a,b))
            yield word, labels, row["track"], start, stop, round(seconds*1000)


def report(rows, units):
    options = defaultdict(list)
    for word, labels, track, start, stop, ms in rows:
        options[tuple(labels)].append((word,track,start,stop,ms))
    for unit in units:
        labels = tuple(unit["phones"])
        if len(labels)<3 or unit.get("lexemes") or labels not in options:
            continue
        current = unit["stop"]-unit["start"]
        longer = [r for r in options[labels] if r[3]-r[2] >= current+.050*RATE]
        if longer:
            yield unit["file"], labels, round(current*1000/RATE), longer


def candidates(corpus, usage, units):
    """Rank complete word alternatives by inventory use and available length."""
    from experiments.archive.focus_duration import WEAK
    from experiments.archive.vowel_usage import candidates as sequences

    options = list(report(inventory(corpus), units))
    wanted = {}
    for file, labels, ms, takes in options:
        full = [(track, start) for word, track, start, stop, _ in takes if word not in WEAK]
        count = usage["counts"].get(file, 0)
        if len(full) >= 5 and count >= 10:
            wanted[labels] = (count, set(full), ms)
    requests = [(key, max(20, n), 0) for key, (n, _, _) in wanted.items()]
    for labels, entries, _ in sequences(corpus, dict(usage, missing=requests)):
        _, allowed, current = wanted[labels]
        entries = [e for e in entries if any((e.track, e.start+i) in allowed for i in range(-2, 3))
                   and 49 <= (e.stop-e.start)*1000/RATE-current <= 170]
        if len(entries) >= 3:
            yield labels, entries, .4


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    units = json.loads((args.bank/'bank.json').read_bytes())["units"]
    results = list(report(inventory(args.corpus), units))
    print(len(results), "regions with longer alternatives", sum(len(r[3])>=5 for r in results),
          "with at least five")
    with args.output.open("x") as stream:
        json.dump(results, stream, ensure_ascii=False, separators=(",",":"))
