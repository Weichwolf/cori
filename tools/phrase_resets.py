#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure pitch changes around printed boundaries on independently aligned WAVs."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import parselmouth

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"sounds/speech"))
from control_clause import clauses


def changes(path, words, cuts, window=.3):
    pitch = parselmouth.Sound(str(path)).to_pitch(.01, 85, 420)
    t = pitch.xs()
    hz = pitch.selected_array["frequency"]

    def centre(a, b):
        keep = (t >= a) & (t < b) & (hz > 0)
        if keep.sum() < 4:
            return np.nan
        return 1200*np.log2(np.median(hz[keep])/194)

    values = []
    for left, mid, right in zip(cuts, cuts[1:], cuts[2:]):
        end = words[mid-1][1]
        start = words[mid][0]
        before = centre(max(words[left][0], end-window), end)
        after = centre(start, min(words[right-1][1], start+window))
        values.append([1000*(start-end), before, after, after-before])
    return np.asarray(values).reshape(-1, 4)


def measure(folder):
    groups = {}
    with (folder/"audit/result/words.csv").open() as f:
        for row in csv.DictReader(f):
            groups.setdefault((row["case"], row["variant"]), {})[int(row["index"])] = row
    variants = sorted({v for _,v in groups})
    values = []
    for case in sorted({c for c,_ in groups}):
        text = (folder/"synth/cori"/(case+"--python.lab")).read_text()
        parts = list(clauses(text, complete=True))
        cuts = np.cumsum([0]+[len(words) for words,_ in parts])
        tokens = [w for words,_ in parts for w in words]
        scores = []
        for name in ["original", *variants]:
            rows = groups[case, variants[0] if name == "original" else name]
            if [rows[i]["word"] for i in range(len(rows))] != tokens:
                raise ValueError(f"Inconsistent transcript in {case}")
            source = "original" if name == "original" else "generated"
            words = [(float(rows[i][source+"_start"]), float(rows[i][source+"_end"]))
                     for i in range(len(rows))]
            scores.append(changes(folder/"clips"/f"{case}--{name}.wav", words, cuts))
        values.append(np.stack(scores, 1))
    data = np.concatenate(values)
    print("original", *variants)
    for threshold in (0, 150):
        group = data[data[:, 0, 0] >= threshold]
        valid = group[np.isfinite(group).all((1, 2))]
        print("minimum gap ms", threshold, "shared", len(valid), "/", len(group))
        if len(valid):
            print("median reset cents", np.median(valid[:, :, 3], 0).round(1))
            print("mean absolute errors (ms, before/after/reset cents)")
            print(abs(valid[:, 1:]-valid[:, :1]).mean(0).round(1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alignment", type=Path)
    measure(parser.parse_args().alignment)
