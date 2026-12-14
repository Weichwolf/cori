# SPDX-License-Identifier: GPL-3.0-only
"""Measure word duration and voiced half pitch at frozen opening accents."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
import torch

from experiments.evaluation.willows_score import read_tier, verified_render
from experiments.neural.reset_targets import acoustic
from experiments.neural.sentence_levels import windows, words
from experiments.neural.turn_score import spans
from inference.models.reading_opening import opening
from inference.models.reading_word_accent import sentence_parts, sentence_lengths


def locations(text, expected, state):
    tokens, indices = [], []
    for piece in windows(text, state):
        offset = 0
        ids = words(piece)
        for n in sentence_lengths(sentence_parts(piece)):
            i = opening(ids[offset:offset+n])
            if i is not None and n >= 4:
                indices.append(len(tokens)+offset+i)
            offset += n
        if offset != len(ids):
            raise ValueError("Window lengths differ")
        tokens.extend(ids)
    if tokens != expected:
        raise ValueError("Frozen word sequence differs")
    return indices


def measurements(data, selected, floor=85):
    ids, speech, _, _, hop = data
    pitch, _ = acoustic(data, floor)
    values = []
    for i in selected:
        word = (ids == i) & speech
        active = pitch[word & (pitch > 0)]
        halves = np.array_split(1200*np.log2(active/194), 2)
        values.append([1000*word.sum()*hop, *(h.mean() if len(h) >= 2 else np.nan for h in halves)])
    return np.array(values)


def reference(folder, key, expected):
    grid = folder/"grids/cori"/f"{key}.TextGrid"
    labels = [(a, b, w) for a, b, w in read_tier(grid, "words") if w]
    start = json.loads((folder/"reference-ranges.json").read_bytes())[key]["start"]
    labels = labels[start:start+len(expected)]
    if [w for a, b, w in labels] != expected:
        raise ValueError("Reference differs from printed words")
    rate, pcm = wavfile.read(folder/"clips/cori"/f"{key}.wav")
    hop = round(rate/100)
    times = (np.arange(len(pcm)//hop)+.5)*hop/rate
    ids = np.searchsorted([b for a, b, w in labels], times).clip(max=len(labels)-1)
    active = (times >= np.array([a for a, b, w in labels])[ids]) & (times < labels[-1][1])
    return ids, active, pcm, rate, hop/rate


def score(parent, root, folder, floor=85):
    state = torch.load(parent, weights_only=True, map_location="cpu")
    data = json.loads((root/"text.json").read_bytes())
    models = verified_render(root, data)
    rows = []
    for key, (_, _, text, expected) in data.items():
        selected = locations(text, expected, state)
        if not selected:
            continue
        recordings = [reference(folder, key, expected)]
        recordings.extend(spans(root/m, key, state["vocab"]["#"]) for m in models)
        clocks = [(np.bincount(ids[mask]), np.bincount(ids[~mask]+1, minlength=len(expected)+1))
                  for ids, mask, *_ in recordings[1:]]
        duration, gaps = clocks[0]
        for lengths, pauses in clocks[1:]:
            if not np.array_equal(gaps, pauses) or set(np.flatnonzero(duration != lengths))-set(selected):
                raise ValueError("Changed a pause or an unselected word")
        observations = np.stack([measurements(r, selected, floor) for r in recordings])
        for index, word in enumerate(selected):
            rows.append((key, word, expected[word], observations[:, index]))
    values = np.stack([row[-1] for row in rows])
    print(models, len(rows), "openings")
    for label, x in (("ms", values[:, :, :1]), ("pitch", values[:, :, 1:]),
                     ("movement", np.diff(values[:, :, 1:], axis=2))):
        error = abs(x[:, 1:]-x[:, :1])
        valid = np.isfinite(error).all(1)
        paired = error.transpose(0, 2, 1)[valid]
        passage = np.broadcast_to(np.array([r[0] for r in rows])[:, None], valid.shape)[valid]
        means = np.stack([paired[passage == key].mean(0) for key in np.unique(passage)])
        changes = means[:, 1:]-means[:, :1]
        draws = np.random.default_rng(1081).integers(len(means), size=(10000, len(means)))
        interval = np.quantile(changes[draws].mean(1), [.025, .975], axis=0).T
        print(label, len(paired), paired.mean(0).round(2), "mean passage change and 95% CI",
              np.c_[changes.mean(0), interval].round(2))
        if label == "movement":
            for i in (np.argmax(paired[:, 1]), np.argmin(paired[:, 1]-paired[:, 0]),
                      np.argmax(paired[:, 1]-paired[:, 0])):
                print(rows[np.flatnonzero(valid)[i]][:3], paired[i].round(2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("parent", "root", "folder"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--floor", type=float, default=85)
    score(**vars(cli.parse_args()))
