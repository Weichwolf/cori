# SPDX-License-Identifier: GPL-3.0-only
"""Measure pitch changes at quoted turns in already frozen and scored passages."""

import argparse
import json
from pathlib import Path

import numpy as np
import parselmouth

from experiments.evaluation.opening_pauses import aligned, spans, verified_render
from inference.models.reading_dialogue import quoted
from inference.models.reading_prominence import sentence_lengths
from inference.models.reading_word_accent import sentence_parts


def edges(text):
    q, _ = quoted(text)
    offset = 0
    for length in sentence_lengths(sentence_parts(text)):
        stop = offset+length
        cuts = [offset]+[i for i in range(offset+1, stop) if q[i] != q[i-1]]+[stop]
        for a, b, c in zip(cuts, cuts[1:], cuts[2:]):
            yield a, b, c, bool(q[b])
        offset = stop
    if offset != len(q):
        raise ValueError("Inconsistent word count")


def voiced(audio, rate, times):
    pitch = parselmouth.Sound(audio.astype(float), rate).to_pitch_ac(
        time_step=.01, pitch_floor=85, pitch_ceiling=520)
    freq = pitch.selected_array["frequency"]
    clock = pitch.xs()
    return [1200*np.log2(freq[(clock >= a) & (clock < b) & (freq > 0)]) for a, b in times]


def readings(root, folder):
    data = json.loads((root/"text.json").read_bytes())
    models = verified_render(root, data)
    ranges = json.loads((folder/"reference-ranges.json").read_bytes())
    scores = json.loads((folder/"scores.json").read_bytes())
    for row in scores["results"]:
        key = row["key"]
        _, _, text, tokens = data[key]
        words, audio, rate = aligned(folder, key, tokens, ranges[key]["start"])
        times = [(a, b) for a, b, _ in words]
        tracks = [voiced(audio, rate, times)]
        clocks = [times]
        for model in models:
            ids, active, pcm, sr, hop = spans(root/model, key, 1)
            indices = [np.flatnonzero((ids == i) & active) for i in range(len(words))]
            times = [(v[0]*hop, (v[-1]+1)*hop) for v in indices]
            if len(clocks) > 1 and times != clocks[1]:
                raise ValueError("Timing changed")
            tracks.append(voiced(pcm, sr, times))
            clocks.append(times)
        yield key, text, tracks, clocks


def compare(root, folder):
    results = []
    for key, text, tracks, clocks in readings(root, folder):
        for a, b, c, entering in edges(text):
            sides = [[np.concatenate(r[a:b]), np.concatenate(r[b:c])] for r in tracks]
            if min(len(s) for pair in sides for s in pair) < 4:
                continue
            jump = [float(np.median(right)-np.median(left)) for left, right in sides]
            results.append(dict(key=key, index=b, entering=entering, jump=jump,
                                seconds=[t[b][0] for t in clocks]))
    (folder/"turns.json").write_text(json.dumps(results, indent=2))
    for direction in (None, True, False):
        subset = [r for r in results if direction is None or r["entering"] == direction]
        if not subset:
            continue
        values = np.array([r["jump"] for r in subset])
        error = abs(values[:, 1:]-values[:, :1])
        print(direction, len(values), "median jump", np.median(values, 0).round(1),
              "MAE", error.mean(0).round(1))
        if direction is None:
            change = error[:, 1:]-error[:, :1]
            keys = np.array([r["key"] for r in subset])
            grouped = np.stack([change[keys == k].mean(0) for k in np.unique(keys)])
            draws = np.random.default_rng(1111).integers(len(grouped), size=(10000, len(grouped)))
            ci = np.quantile(grouped[draws].mean(1), [.025, .975], axis=0)
            print(len(grouped), "passages", np.vstack((grouped.mean(0), ci)).round(1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    compare(**vars(parser.parse_args()))
