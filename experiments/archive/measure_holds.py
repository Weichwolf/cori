#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare aligned words containing extended MIDI gates across matched renders."""

import argparse
import csv
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, RATE, read_voice


def load(folder, source):
    bank = read_voice(source)
    takes = {u["file"]:(u["track"],u["source_start"],u["source_stop"]) for u in bank["units"]}
    rows = {}
    with (folder/"result/words.csv").open() as stream:
        for row in csv.DictReader(stream):
            rows.setdefault(row["case"], []).append(row)
    if not rows:
        raise ValueError("Missing aligned words")
    for case, words in sorted(rows.items()):
        midi = folder/"midi"/f"{case}--{words[0]['variant']}.mid"
        if not midi.exists():
            midi = folder/f"{case}.mid"
        events = performance(midi,bank,PRELUDE)["events"]
        for event in events:
            event["take"] = takes[event["file"]]
        yield case,words,events


def changed_words(words, before, after):
    changed = set()
    for left, right in zip(before, after, strict=True):
        if left["file"] != right["file"] or ("gate" in left) != ("gate" in right):
            raise ValueError("Sample selections differ")
        # Ignore sub-millisecond differences from wheel phase integration.
        if right.get("gate", 0) - left.get("gate", 0) <= .001*RATE:
            continue
        centre = (left["at"] + left["gate"]/2)/RATE
        for i, row in enumerate(words):
            if float(row["generated_start"]) <= centre < float(row["generated_end"]):
                changed.add(i)
                break
    return changed


def selection_words(words, before, after):
    """Include the adjoining attacks around each edit in baseline coordinates."""
    changed = set()
    # A replacement bank can reuse the file name for a different recording.
    match = SequenceMatcher(None,[e.get("take",e["file"]) for e in before],
                            [e.get("take",e["file"]) for e in after],autojunk=False)
    for op,i,j,_,_ in match.get_opcodes():
        if op=="equal":
            continue
        start = before[i-1]["at"]/RATE if i else 0.
        stop = before[j]["at"]/RATE if j<len(before) else float("inf")
        for index,row in enumerate(words):
            if float(row["generated_start"])<=stop and float(row["generated_end"])>=start:
                changed.add(index)
    return changed


def compare(entries,selection=False):
    affected = selection_words if selection else changed_words
    groups = []
    for cases in zip(*(load(*e) for e in entries), strict=True):
        ident, words, events = cases[0]
        marked = set()
        for case, other, notes in cases[1:]:
            if case != ident:
                raise ValueError("Different case lists")
            marked.update(affected(words, events, notes))
        for i, rows in enumerate(zip(*(c[1] for c in cases), strict=True)):
            if any(len({r[key] for r in rows}) != 1
                   for key in ("word", "index", "original_start", "original_end")):
                raise ValueError("Different reference intervals")
            if i in marked:
                groups.append([(float(r["duration_difference_ms"]), float(r["spectral_distance_db"]))
                               for r in rows])
    if not groups:
        raise ValueError("No aligned words affected by the requested edits")
    values = np.asarray(groups)
    print(len(groups), "aligned words near sample edits" if selection else "aligned words with longer gates")
    for (_, source), data in zip(entries, values.transpose(1, 0, 2), strict=True):
        error, distance = data.T
        print(source.name, "bias ms", round(error.mean(), 2), "mean absolute ms",
              round(abs(error).mean(), 2), "mean distance dB", round(distance.mean(), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", nargs=2, type=Path, action="append", required=True,
                        metavar=("RUN", "BANK"))
    parser.add_argument("--selection",action="store_true",help="Compare changes in sample sequence")
    args = parser.parse_args()
    if len(args.entry) < 2:
        parser.error("Expected a baseline and at least one comparison")
    compare(args.entry,args.selection)
