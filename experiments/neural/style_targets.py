#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure paired pitch, duration, spectral balance and periodicity from PCM."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.style_data import WORK, records
from experiments.neural.phonation_data import periodicity, VOWELS, VALID
from experiments.neural.transition_playback import reading, word_clock, summarize, STEP, RATE
from inference.models.reading_style import regions, features, UNITS


def timbre(wave, words, vowel, hop, rate):
    radius = round(.02*rate)
    ids = np.flatnonzero(vowel & (words >= 0))
    centres = (ids*hop+hop//2).clip(radius, len(wave)-radius)
    windows = wave[centres[:, None]+np.arange(-radius, radius)]
    x = torch.tensor(windows, dtype=torch.float32, device="cuda")
    if not len(x):
        return words[ids], np.empty((0, 2))
    power = torch.fft.rfft(x*torch.hann_window(x.size(-1), device=x.device)).abs().square()
    # 40 ms windows give approximately 25 Hz bins.
    tilt = 10*torch.log10((power[:, 80:240].sum(-1)+1e-10)/(power[:, 4:40].sum(-1)+1e-10))
    return words[ids], torch.stack([tilt, periodicity(x, rate)], -1).cpu().numpy()


def original(record, training):
    name, group, _, _ = record
    if (int(name.split("-")[0]) in VALID) == training:
        raise ValueError("Wrong inventory partition")
    a, b = group[0][0], group[-1][1]
    i, j = group[0][2], group[-1][3]
    with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as data:
        idx = data["idx"][a:b]
        hz = data["f0"][a:b]
        labels = data["labels"][idx]
        words = data["onset"][i:j].cumsum()[idx-i]-1
        wave = data["x"][a*160:b*160]
    clock = summarize(words, labels != "#", 1200*np.log2(hz.clip(min=1)/194), hz > 0, 10)
    return clock, timbre(wave, words, np.array([p[0] in VOWELS for p in labels]), 160, 16000)


def generated(folder, key, vocab):
    frames = np.load(folder/(key+".npy"))
    rate, wave = wavfile.read(folder/(key+".wav"))
    if rate != RATE or len(wave) != len(frames)*STEP:
        raise ValueError("Waveform clock mismatch")
    vowel = np.isin(frames[:, 2], [v for k, v in vocab.items() if k[0] in VOWELS])
    return reading(folder, key, vocab["#"]), timbre(wave, word_clock(frames), vowel, STEP, RATE)


def difference(real, pred, a, b):
    def colour(data):
        ids, values = data[1]
        window = values[(ids >= a) & (ids < b)]
        return np.median(window, axis=0) if len(window) >= 4 else np.full(2, np.nan)
    r, p = real[0][a:b], pred[0][a:b]
    active = np.minimum(r[:, 3:], p[:, 3:]) >= 2
    cents = (r[:, 1:3]-p[:, 1:3])[active]
    if len(cents) < 2 or r[:, 0].sum() == 0:
        return None
    left, right = np.array_split(cents, 2)
    y = np.array([left.mean(), right.mean(), np.log(r[:, 0].sum()/p[:, 0].sum()),
                  *(colour(real)-colour(pred))])
    return y if np.isfinite(y).all() else None


@torch.inference_mode()
def collect(folder):
    vocab = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")["vocab"]
    rows = []
    for key, record in records(WORK/"dash-joins", False).items():
        held = hashlib.sha256(record[0].encode()).digest()[0] < 51
        spans, parts = regions(record[2])
        x = features(spans, parts, True, "cuda").cpu()
        real, pred = original(record, True), generated(folder, key, vocab)
        for i, (a, b, _) in enumerate(spans):
            delta = difference(real, pred, a, b)
            if delta is not None:
                rows.append((key, i, held, x[i], torch.tensor(delta/UNITS, dtype=torch.float32)))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    rows = collect(args.folder/"inverted")
    print(len(rows), "inner", sum(r[2] for r in rows))
    torch.save(rows, args.folder/"targets.pt")
