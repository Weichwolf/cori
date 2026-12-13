#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure spectral movement across matched uninterrupted phone boundaries."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.spectral_clock import envelope
from experiments.evaluation.vowel_envelope_score import WORK, matched_phones, mel_samples
from inference.frontend.text import VOWELS


def joins(root, key, models, symbols, ranges):
    previous = None
    observed = []
    for word, original, rendered in matched_phones(root, key, models, symbols, ranges):
        for source, generated in zip(original, rendered, strict=True):
            if previous is not None:
                last_word, last_source, last_generated = previous
                gaps = source[0]-last_source[1], generated[0]-last_generated[1]
                phones = (last_source, source, last_generated, generated)
                durations = [b-a for a, b, _ in phones]
                if word-last_word <= 1 and all(-.005 <= d <= .015 for d in gaps) and min(durations) >= .028:
                    observed.append(((source[0]+last_source[1])*.5, (generated[0]+last_generated[1])*.5,
                                     last_source[2], source[2]))
            previous = word, source, generated
    return observed


def motion(path, times):
    offsets = np.array([-.024, -.012, .012, .024])
    frames = mel_samples(path, (times[:, None]+offsets).ravel()).reshape(-1, len(offsets), 80)
    return envelope(frames[:, 2:].mean(1)-frames[:, :2].mean(1))


def score(root, outcome, symbols, ranges):
    models = outcome["models"]
    results = []
    for row in outcome["results"]:
        key = row["key"]
        matched = joins(root, key, models, symbols, ranges[key])
        if not matched:
            continue
        original, rendered, left, right = zip(*matched, strict=True)
        ref = motion(root/"scored/clips/cori"/(key+".wav"), np.array(original))
        measure = torch.stack([motion(root/"frozen"/model/(key+".wav"), np.array(rendered)) for model in models])
        distance = (measure-ref).abs().mean(-1)*(20/np.log(10))
        mixing = [(a[0] in VOWELS) != (b[0] in VOWELS) for a, b in zip(left, right, strict=True)]
        results.append(dict(key=key, distance=distance.tolist(), vowel_consonant=mixing))
    if not results:
        raise ValueError("No uninterrupted matched phone boundaries")
    distances = np.concatenate([r["distance"] for r in results], axis=1)
    filtered = np.concatenate([r["vowel_consonant"] for r in results])
    for label, rows in (("all matched joins", distances), ("consonant–vowel joins", distances[:, filtered])):
        if rows.shape[1]:
            print(label, rows.shape[1], "median dB", np.median(rows, axis=1).round(3), flush=True)
    (root/"scored/boundaries.json").write_text(json.dumps(dict(models=models, results=results), indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="Trial with frozen and scored catalogue panels")
    root = cli.parse_args().root
    torch.set_num_threads(1)
    outcome = json.loads((root/"scored/scores.json").read_bytes())
    ranges = json.loads((root/"scored/reference-ranges.json").read_bytes())
    symbols = torch.load(WORK/"neural/neural.pt", weights_only=True, map_location="cpu")["vocab"]
    score(root, outcome, symbols, ranges)
