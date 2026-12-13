#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Score the waveform envelopes of held vowels with exactly matched pronunciations."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK
from inference.frontend.text import VOWELS
from training.corpus.alignment_io import read_tier
from experiments.neural.vowel_envelope import differences
from experiments.evaluation.listening_pairs import normalize
from experiments.neural.turn_score import word_clock
from inference.models.vocoder import RATE, STEP, spectrum


def mel_samples(path, times):
    audio = torch.tensor(.1*normalize(path), dtype=torch.float32)
    bands = spectrum(audio[None])[0]
    position = torch.as_tensor(times*RATE/STEP, dtype=torch.float32).clamp(0, len(bands)-1)
    left = position.long()
    right = (left+1).clamp(max=len(bands)-1)
    return torch.lerp(bands[left], bands[right], (position-left)[:, None])


def matched_phones(root, key, names, symbols, ranges):
    """Yield both phone clocks for words with identical pronunciations."""
    rendered = root/"frozen"
    original = root/"scored"
    reading = np.load(rendered/names[0]/(key+".npy"))
    for model in names[1:]:
        controls = np.load(rendered/model/(key+".npy"))
        if (not np.array_equal(reading[:, :-3], controls[:, :-3]) or
                not np.array_equal(reading[:, -2:], controls[:, -2:])):
            raise ValueError(f"Different clocks for {key}/{model}")
    vocab = {number: phone for phone, number in symbols.items()}
    start = np.flatnonzero(reading[:, -1] < -1+2/(7*np.exp(reading[:, -2])))
    stop = np.r_[start[1:], len(reading)]
    words = word_clock(reading)
    grid = original/"grids/cori"/(key+".TextGrid")
    grid_words = [(a, b, w) for a, b, w in read_tier(grid, "words") if w]
    grid_phones = [(a, b, p) for a, b, p in read_tier(grid, "phones") if p and p != "sil"]
    if [w for _, _, w in grid_words] != ranges["labels"]:
        raise ValueError(f"Mismatched reference words for {key}")
    anchors = grid_words[ranges["start"]:ranges["start"]+words[-1]+1]
    if len(anchors) != words[-1]+1:
        raise ValueError(f"Mismatched word count for {key}")
    for i, (left, right, _) in enumerate(anchors):
        reference = [(a, b, p) for a, b, p in grid_phones if left <= (a+b)/2 <= right]
        predicted = []
        for a, b in zip(start, stop, strict=True):
            if words[a] == i:
                phone = vocab[int(reading[a, 2])]
                if phone != "#":
                    predicted.append((a*STEP/RATE, b*STEP/RATE, phone))
        if [p for _, _, p in reference] == [p for _, _, p in predicted]:
            yield i, reference, predicted


def compare(root, key, names, symbols, ranges):
    labels = []
    reference_times, reading_times = [], []
    phases = np.array([.30, .50, .70])
    for _, reference, predicted in matched_phones(root, key, names, symbols, ranges):
        for (a, b, label), (x, y, _) in zip(reference, predicted, strict=True):
            if label[0] not in VOWELS or min(b-a, y-x) < .035:
                continue
            reference_times.extend(a+(b-a)*phases)
            reading_times.extend(x+(y-x)*phases)
            labels.append(label)
    if not labels:
        return None
    target = mel_samples(root/"scored/clips/cori"/(key+".wav"), np.array(reference_times))
    times = np.array(reading_times)
    output = torch.stack([mel_samples(root/"frozen"/m/(key+".wav"), times) for m in names])
    shape, transport = differences(output, target)
    return dict(key=key, phones=labels,
                envelope=shape.reshape(len(names), -1, 3).mean(-1).mul(20/np.log(10)).tolist(),
                transport=transport.reshape(len(names), -1, 3).mean(-1).tolist())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="Trial with frozen and scored catalogue panels")
    root = cli.parse_args().root
    torch.set_num_threads(1)
    metrics = json.loads((root/"scored/scores.json").read_bytes())
    ranges = json.loads((root/"scored/reference-ranges.json").read_bytes())
    symbols = torch.load(WORK/"neural/neural.pt", weights_only=True, map_location="cpu")["vocab"]
    rows = [row for case in metrics["results"]
            if (row := compare(root, case["key"], metrics["models"], symbols, ranges[case["key"]])) is not None]
    if not rows:
        raise ValueError("No matched vowels in the frozen panel")
    print(metrics["models"], "passages", len(rows), "vowels", sum(len(r["phones"]) for r in rows))
    for kind in ("envelope", "transport"):
        pooled = np.concatenate([r[kind] for r in rows], axis=1)
        print(kind, "median", np.median(pooled, axis=1).round(4), "mean", pooled.mean(axis=1).round(4))
    (root/"scored/vowels.json").write_text(json.dumps(dict(models=metrics["models"], results=rows), indent=2)+"\n")
