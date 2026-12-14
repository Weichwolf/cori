# SPDX-License-Identifier: GPL-3.0-only
"""Measure the first sentence of direct speech after an attributed quotation."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.evaluation.turn_register import readings
from inference.models.reading_prominence import sentence_lengths
from inference.models.reading_word_accent import sentence_parts
from inference.models.reading_dialogue import quoted


def continuations(text):
    """Pair the last quoted span of a mixed sentence with its quoted successor."""
    flags, _ = quoted(text)
    start = 0
    prior = None
    for length in sentence_lengths(sentence_parts(text)):
        stop = start+length
        q = flags[start:stop]
        if prior and all(q) and length >= 2:
            yield prior, (start, stop)
        prior = None
        if any(q) and not all(q):
            end = stop-q[::-1].index(True)
            begin = end-1
            while begin > start and flags[begin-1]:
                begin -= 1
            prior = (begin, end)
        start = stop
    if start != len(flags):
        raise ValueError("Inconsistent sentence lengths")


def evaluate(root, folder):
    scores = json.loads((folder/"scores.json").read_bytes())
    if scores["models"] != ["seven", "carry"]:
        raise ValueError("Expected Seven and Carry in order")
    rows = []
    for key, text, tracks, clocks in readings(root, folder):
        for left, right in continuations(text):
            samples = [[np.concatenate(t[a:b]) for a, b in (left, right)] for t in tracks]
            if min(len(s) for pair in samples for s in pair) < 4:
                continue
            pitch = np.array([[np.median(s) for s in pair] for pair in samples])
            change = pitch[:, 1]-pitch[:, 0]
            i = right[0]
            gaps = [1000*(t[i][0]-t[i-1][1]) for t in clocks]
            rows.append(dict(key=key, index=i, jump=change.tolist(), gaps=gaps,
                             pitch=pitch[:, 1].tolist(), seconds=[t[right[0]][0] for t in clocks]))
    (folder/"carry.json").write_text(json.dumps(rows, indent=2))
    return rows


def summary(rows):
    keys = np.array([r["key"] for r in rows])
    rng = np.random.default_rng(1611)
    print(len(rows), "continuations", len(set(keys)), "passages")
    gaps = np.array([r["gaps"] for r in rows])
    print("median aligned gap ms", np.median(gaps, 0).round(1),
          "longer", (gaps[:, 1] > gaps[:, 0]).sum(),
          "median paired excess", np.median(gaps[:, 1]-gaps[:, 0]).round(1))
    for field in ("jump", "pitch"):
        values = np.array([r[field] for r in rows])
        errors = abs(values[:, 1:]-values[:, :1])
        means = np.stack([errors[keys == k].mean(0) for k in np.unique(keys)])
        change = means[:, 1]-means[:, 0]
        draws = rng.choice(change, (10000, len(change))).mean(1)
        print(field, "passage MAE", means.mean(0).round(1), "improved", (change < 0).sum(),
              "delta", round(change.mean(), 1), np.quantile(draws, [.025, .975]).round(1))
        if field == "jump":
            print("median absolute change", np.median(abs(values), 0).round(1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    pooled = []
    for name in ("moving-pictures", "secret-agent", "scarlet-letter"):
        data = evaluate(root/(name+"-frozen"), root/(name+"-scored"))
        print(name)
        if data:
            summary(data)
        pooled.extend(data)
    if pooled:
        summary(pooled)
