#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare speech durations, pace and prosody on a complete frozen playback panel."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.cadence_score import WORK, collect, sample
from experiments.neural.transition_playback import paired, word_clock, STEP, RATE


def clock(frames, silence):
    words = word_clock(frames)
    speech = frames[:, 2] != silence
    counts = np.bincount(words[speech])
    pauses = np.bincount(words[~speech]+1, minlength=len(counts)+1)
    return counts*1000*STEP/RATE, pauses


def pauses(name, part, predicted=None):
    """Compare internal aligned silence spans, excluding recording edges."""
    with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as target:
        idx = target["idx"][part[0][0]:part[-1][1]]
        speech = target["labels"][idx] != "#"
    index = 0
    for row in part[:-1]:
        index += len(row[4])
        left = np.flatnonzero(speech & (idx < row[3]))[-1]
        right = np.flatnonzero(speech & (idx >= row[3]))[0]
        gap = dict(mark=row[5], word=row[4][-1], actual=int(right-left-1)*10)
        if predicted is not None:
            gap["predicted"] = float(predicted[index]*1000*STEP/RATE)
        yield gap


def report(folder, models, remainder):
    rows = collect(folder, models, remainder, all_words=True)
    silence = torch.load(WORK/"inverted/attention.pt", map_location="cpu", weights_only=True)["vocab"]["#"]
    phrases, boundaries = [], []
    offset = 0
    for key, (name, part, _, _) in sample(False, remainder).items():
        sizes = [len(unit[4]) for unit in part]
        words = rows[offset:offset+sum(sizes)]
        offset += len(words)
        if any(row["key"] != key for row in words):
            raise ValueError("Passage mismatch")
        clocks, gaps = zip(*(clock(np.load(folder/m/(key+".npy")), silence) for m in models))
        if any(not np.array_equal(gaps[0], g) for g in gaps):
            raise ValueError("Pause lengths changed")
        boundaries.extend(dict(key=key, **r) for r in pauses(name, part, gaps[0]))
        real = np.array([np.exp([r["log_duration"][m] for r in words])*x
                         for m, x in zip(models, clocks)])
        np.testing.assert_allclose(real, real[:1].repeat(len(models), 0), atol=.001)
        errors = np.array(clocks)-real[0]
        for row, diff in zip(words, errors.T, strict=True):
            row["word_ms"] = dict(zip(models, diff))
        for phrase in np.split(errors, np.cumsum(sizes)[:-1], axis=1):
            phrases.append(dict(key=key, phrase_ms=dict(zip(models, phrase.sum(1).round(8)))))
    (folder/"pace.json").write_text(json.dumps(dict(words=rows, clauses=phrases, pauses=boundaries)))
    for category, subset in (("words", [abs(r["word_ms"][models[0]]) for r in rows]),
                             ("clauses", [abs(r["phrase_ms"][models[0]]) for r in phrases]),
                             ("pauses", [abs(r["actual"]-r["predicted"]) for r in boundaries])):
        err = np.array(subset)
        print(category, len(err), "mean", round(err.mean(), 2), "over 100/250 ms",
              int((err > 100).sum()), int((err > 250).sum()))
    print("models", models)
    for field in ("word_ms", "phrase_ms", "tempo_change", "early_cents", "late_cents", "level_db"):
        subset = [r for r in (phrases if field == "phrase_ms" else rows) if r[field]]
        values = np.abs([[r[field][m] for m in models] for r in subset])
        print(field, len(subset), "MAE", values.mean(0).round(5), "median", np.median(values, 0).round(5))
        print([paired(subset, field, models[0], m) for m in models[1:]])
    for model in models[1:]:
        print(model, "changed", sum(abs(r["word_ms"][model]-r["word_ms"][models[0]]) > 1 for r in rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("models", nargs="+")
    cli.add_argument("--remainder", action="store_true")
    args = cli.parse_args()
    report(args.folder, args.models, args.remainder)
