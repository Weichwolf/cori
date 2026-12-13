#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Search integer BP12 and CC53 settings on matched inventory phone centres."""

import argparse
from collections import defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path

import numpy as np
from scipy.signal import freqz

from experiments.archive.bank import RATE
from inference.frontend.text import SILENCE, phone
from training.corpus.alignment_io import read_tier
from experiments.evaluation.compare_book import audio
from experiments.archive.fit_pcm import grids, inventory
from experiments.archive.phone_envelope import family
from experiments.archive.speech_filter import coefficients


def observations(folder, case, variant):
    name = f"{case}--{variant}"
    x = audio(folder/"clips"/(name+".wav"))
    grid = folder/"clean/grids"/(name+".TextGrid")
    points = [(a, b, phone(label)) for a, b, label in read_tier(grid, "phones")
              if phone(label) not in (None, SILENCE)]
    centres = np.array([round((a+b)*RATE/2) for a, b, _ in points])
    windows = x[(centres[:, None]+np.arange(-551, 551)).clip(0, len(x)-1)]
    power = abs(np.fft.rfft(windows*np.hanning(1102)/551, n=2048))**2
    keep = np.array([b-a >= .035 for a, b, _ in points]) & (power.sum(1) > 1e-4)
    return [p for _, _, p in points], power, keep


def pairs(folder):
    result = defaultdict(list)
    for row in inventory(folder):
        ref, x, left = observations(folder, row["id"], "original")
        syn, y, right = observations(folder, row["id"], "inventory")
        for i, j, n in SequenceMatcher(None, ref, syn, autojunk=False).get_matching_blocks():
            for k in range(n):
                if left[i+k] and right[j+k]:
                    result[family(ref[i+k])].append((row["track"], x[i+k], y[j+k]))
    return result


def choices():
    yield (0, 0, 0), np.ones(1025)
    for cutoff in range(52, 128, 4):
        for resonance in (0, 12, 24, 36):
            b, a = coefficients(cutoff, resonance)
            if np.max(abs(np.roots(a))) >= 1:
                continue
            _, h = freqz(b, a, worN=1025, include_nyquist=True)
            for depth in range(8, 65, 8):
                power = abs(1+(h-1)*depth/128)**2
                if power.max() < 4:
                    yield (cutoff, resonance, depth), power


def fit(folder):
    import torch
    controls, h = zip(*choices())
    weights = grids()[1][1]
    response = torch.tensor(np.stack(h), dtype=torch.float32, device="cuda")

    def profile(x):
        db = 10*torch.log10((x @ weights).clamp_min(1e-9))
        return db-db.mean(-1, keepdim=True)

    result = {}
    for label, rows in pairs(folder).items():
        tracks, ref, syn = zip(*rows)
        target, signal = [torch.tensor(np.stack(values), dtype=torch.float32, device="cuda")
                          for values in (ref, syn)]
        goal = profile(target)
        test = torch.tensor(np.asarray(tracks)%5 == 0, device="cuda")
        losses = []
        for block in response.split(12):
            estimate = profile(block[:, None, :]*signal[None])
            losses.append((estimate-goal).abs().mean(-1))
        errors = torch.cat(losses)
        train = errors[:, ~test].mean(1).cpu().numpy()
        val = errors[:, test].mean(1).cpu().numpy()
        best = int(train.argmin())
        result[label] = dict(count=len(rows), controls=controls[best],
                             train=[float(train[0]), float(train[best])],
                             validation=[float(val[0]), float(val[best])])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(fit(args.folder), indent=2, allow_nan=False))
