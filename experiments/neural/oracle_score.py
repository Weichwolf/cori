#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Score the training-only reconstruction experiment on identical words."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.oracle_render import panel, target, levels, MODES, WORK, STEP, RATE, word_clock
from experiments.evaluation.compare_book import spectral_measure
from experiments.evaluation.listening_pairs import normalize


def measure(audio, words, active, rate, hop, count):
    db = levels(audio, words, active, hop, count)
    ids = np.flatnonzero(active & (words >= 0))
    duration = np.bincount(words[ids], minlength=count)*1000*hop/rate
    if len(duration) != count or not duration.all():
        raise ValueError("Missing word")
    # Use the book comparison's 44.1 kHz input and level-normalized analysis.
    ratio = {16000: (441, 160), RATE: (2, 1)}[rate]
    signal = resample_poly(audio, *ratio)
    scale = 44100*hop/rate
    cuts = np.searchsorted(words[ids], np.arange(count+1))
    rows = []
    for a, b in zip(cuts, cuts[1:]):
        start = round(ids[a]*scale)
        end = round((ids[b-1]+1)*scale)
        rows.append(spectral_measure(signal[start:end]))
    mel, pitch = map(np.stack, zip(*rows))
    return mel, pitch, duration, db-db.mean()


def score(root, silence, scales=False):
    from experiments.neural.oracle_scale import SCALES
    names = ("base", *SCALES, "pitch") if scales else MODES
    results = []
    for key, record in panel().items():
        ids, active, _, wave = target(record)
        count = len(record[3])
        group = [measure(wave.astype(float), ids, active, 16000, 160, count)]
        for i, name in enumerate(names):
            clock = "base" if scales else MODES[i-i%2]
            x = np.load(root/clock/(key+".npy"))
            rate, pcm = wavfile.read(root/name/(key+".wav"))
            if rate != RATE or len(pcm) != STEP*len(x):
                raise ValueError("Waveform length mismatch")
            group.append(measure(pcm.astype(float)/32768, word_clock(x), x[:, 2] != silence,
                                 rate, STEP, count))
        mel, pitch, duration, db = map(np.stack, zip(*group))
        mask = np.isfinite(pitch).all(0)
        diff = mel[1:]-mel[:1]
        # Compare long-term mean spectral shapes separately from word trajectories.
        rows = dict(mel=np.sqrt(np.mean(diff**2, axis=(2, 3))),
                    pitch=abs(1200*np.log2(pitch[1:, mask]/pitch[0, mask])),
                    time=abs(duration[1:]-duration[:1]), level=abs(db[1:]-db[:1]),
                    contour=abs(np.diff(db[1:]-db[:1], axis=1)),
                    colour=np.sqrt(np.mean(diff.mean((1, 3))**2, axis=1, keepdims=True)))
        results.append(dict(key=key, **{k: v.tolist() for k, v in rows.items()}))
    (root/("scales.json" if scales else "metrics.json")).write_text(json.dumps(results))
    print(names)
    for label in rows:
        values = np.concatenate([r[label] for r in results], 1)
        print(label, values.shape[1], np.median(values, 1).round(3))
        changes = np.array([np.mean(r[label], 1) for r in results])
        if np.isfinite(changes).all():
            print("wins", (changes < changes[:, :1]).sum(0))
        if label in ("mel", "pitch"):
            order = np.argsort(changes[:, -1]-changes[:, 0])
            for i in [order[0], order[-1]]:
                print(results[i]["key"], changes[i].round(2))


def listen(root, seed):
    rng = np.random.default_rng(seed)
    output = root/"listen"
    output.mkdir()
    order = {}
    for key, record in panel().items():
        names = ["reference", "base", "all", "pitch", "time", "level"]
        waves = [normalize(root/name/(key+".wav")) for name in names]
        gain = 30000/max(abs(w).max() for w in waves)
        order[key] = ["reference", *rng.permutation(names[1:])]
        for i, name in enumerate(order[key]):
            audio = waves[names.index(name)]
            wavfile.write(output/f"{key}-{i}.wav", RATE, np.rint(audio*gain).astype(np.int16))
    (output/"key.json").write_text(json.dumps(order, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--seed", type=int, default=163018)
    cli.add_argument("--scales", action="store_true")
    args = cli.parse_args()
    silence = torch.load(WORK/"inverted/attention.pt", map_location="cpu", weights_only=True)["vocab"]["#"]
    if not args.scales:
        listen(args.root, args.seed)
    score(args.root, silence, args.scales)
