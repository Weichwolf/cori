# SPDX-License-Identifier: GPL-3.0-only
"""Score opening comma gaps and quiet runs against verified reference passages."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from experiments.evaluation.willows_score import read_tier, verified_render
from experiments.neural.turn_score import spans, measure
from inference.frontend.clauses import clauses
from experiments.neural.paragraph_playback import quiet


def openings(text, expected):
    previous = ""
    tokens = []
    selected = []
    for group, mark in clauses(text, complete=True):
        tokens.extend(group)
        if previous in ("", ".", "?", "!") and mark == "," and len(group) <= 4 and len(tokens) < len(expected):
            selected.append((len(tokens), " ".join(group)))
        previous = mark
    if tokens != expected:
        raise ValueError("Opening word sequence differs")
    return selected


def aligned(folder, key, expected, offset):
    labels = [(a, b, word) for a, b, word in read_tier(folder/"grids/cori"/f"{key}.TextGrid", "words") if word]
    words = labels[offset:offset+len(expected)]
    if [w for _, _, w in words] != expected:
        raise ValueError("Mismatched reference")
    rate, audio = wavfile.read(folder/"clips/cori"/f"{key}.wav")
    return words, audio, rate


def compare(root, folder):
    data = json.loads((root/"text.json").read_bytes())
    models = verified_render(root, data)
    ranges = json.loads((folder/"reference-ranges.json").read_bytes())
    scored = json.loads((folder/"scores.json").read_bytes())
    results = []
    for entry in scored["results"]:
        key = entry["key"]
        _, _, text, expected = data[key]
        words, audio, rate = aligned(folder, key, expected, ranges[key]["start"])
        readings = [spans(root/name, key, 1) for name in models]
        selected = openings(text, expected)
        clocks = [(np.bincount(ids[mask]), np.bincount(ids[~mask]+1, minlength=len(expected)+1))
                  for ids, mask, *_ in readings]
        speech, gaps = clocks[0]
        for other, pauses in clocks[1:]:
            if not np.array_equal(speech, other) or set(np.flatnonzero(gaps != pauses))-dict(selected).keys():
                raise ValueError("Unrelated word or pause changed")
        for index, opening in selected:
            a, b = words[index-1][1], words[index][0]
            reference = dict(ms=round(1000*(b-a), 4), quiet30=quiet(audio, rate, a, b, 30))
            rendered = [measure(row, index) for row in readings]
            results.append(dict(key=key, opening=opening, index=index, reference=reference, rendered=rendered))
    print(len(results), "openings", models)
    for field in ("ms", "quiet30"):
        ref = np.array([r["reference"][field] for r in results])
        predictions = np.array([[m[field] for m in r["rendered"]] for r in results])
        errors = abs(predictions-ref[:, None])
        keys = np.array([r["key"] for r in results])
        means = np.stack([errors[keys == k].mean(0) for k in np.unique(keys)])
        delta = means[:, 1:]-means[:, :1]
        draws = np.random.default_rng(1091).integers(len(means), size=(10000, len(means)))
        ci = np.quantile(delta[draws].mean(1), [.025, .975], axis=0).T
        print(field, "MAE", errors.mean(0).round(1), "paired change", np.c_[delta.mean(0), ci].round(1))
        if field == "ms":
            print("missed", ((ref[:, None]>=200) & (predictions<100)).sum(0),
                  "extra", ((ref[:, None]<100) & (predictions>=200)).sum(0))
            for i in (errors[:, 1].argmax(), (errors[:, 1]-errors[:, 0]).argmin(),
                      (errors[:, 1]-errors[:, 0]).argmax()):
                print(keys[i], results[i]["opening"], round(ref[i]), predictions[i].round())
    (folder/"openings.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("folder", type=Path)
    compare(**vars(cli.parse_args()))
