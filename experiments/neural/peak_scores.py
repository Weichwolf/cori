#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare the highest pitched word on common voiced words in aligned readings."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK
from inference.frontend.clauses import clauses


def groups(rows, texts):
    """Use the same eligible word set for every candidate in a sentence."""
    cases = {}
    models = sorted({r["variant"] for r in rows})
    for r in rows:
        case = cases.setdefault(r["case"], {})
        key = int(r["index"])
        word = case.setdefault(key, {})
        if r["variant"] in word:
            raise ValueError("Duplicate word index")
        word[r["variant"]] = r
    for case, words in sorted(cases.items()):
        start = 0
        ids = []
        for tokens, mark in clauses(texts[case], complete=True):
            for token in tokens:
                word = words[start]
                if sorted(word) != models or any(r["word"] != token for r in word.values()):
                    raise ValueError(f"Inconsistent alignment at {case} word {start}")
                if all(int(r["voiced_comparison_frames"]) >= 2 and r["generated_pitch_hz"]
                       and r["original_pitch_hz"] for r in word.values()):
                    ids.append(start)
                start += 1
            if mark in ".!?" or start == len(words):
                if len(ids) >= 4:
                    for model in models:
                        selected = [words[i][model] for i in ids]
                        yield case, model, selected
                ids = []
        if start != len(words):
            raise ValueError(f"Incomplete alignment in {case}")


def compare(rows, texts):
    scores = {}
    for case, model, selected in groups(rows, texts):
        target, pred = [1200*np.log2(np.array([float(r[field]) for r in selected])/194)
                        for field in ("original_pitch_hz", "generated_pitch_hz")]
        best = pred.argmax()
        gap = target.max()-target[best]
        height = abs(target.max()-pred.max())
        scores.setdefault(model, []).append([float(gap == 0), gap, height])
    return {model: dict(sentences=len(values), hits=int(np.sum(values, axis=0)[0]),
                        gap_cents=float(np.mean(values, axis=0)[1]),
                        height_cents=float(np.mean(values, axis=0)[2]))
            for model, values in scores.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("alignment", type=Path)
    cli.add_argument("--texts", type=Path, default=WORK/"hard20-wide/synth/cori")
    args = cli.parse_args()
    texts = {p.name.split("--")[0]: p.read_text() for p in args.texts.glob("06-*--python.lab")}
    with (args.alignment/"audit/result/words.csv").open() as f:
        print(json.dumps(compare(list(csv.DictReader(f)), texts), indent=2))
