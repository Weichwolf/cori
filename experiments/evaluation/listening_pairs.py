#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Make anonymous, active-level matched A/B pairs from two modern reading reports."""

import argparse
import json
from pathlib import Path
import random
import secrets

import numpy as np
from scipy.io import wavfile


def normalize(path):
    rate, data = wavfile.read(path)
    return normalize_pcm(data, rate, path)


def normalize_pcm(data, rate, path):
    if rate not in (22050, 44100) or data.dtype != np.int16 or data.ndim != 1 or not data.any():
        raise ValueError(f"Expected nonempty mono PCM16 at 22.05 or 44.1 kHz in {path}")
    signal = data.astype(float)
    # Keep windows within 30 dB of the strongest 20 ms window.
    window = rate//50
    power = np.pad(signal, (0, -len(signal)%window)).reshape(-1, window)
    power = np.mean(power**2, axis=1)
    return signal/np.sqrt(power[power >= power.max()/1000].mean())


def pairs(first, second, output, seed):
    folders = [first, second]
    reports = [json.loads((folder/"report.json").read_bytes()) for folder in folders]
    cases = [{k:v["text"] for k,v in r["cases"].items()} for r in reports]
    if not cases[0] or cases[0] != cases[1]:
        raise ValueError("Mismatched prompts")
    output.mkdir()
    rng = random.Random(seed)
    key = dict(seed=seed, models=[r["sha256"] for r in reports], first={}, identical=[])
    for name in sorted(cases[0]):
        if not name.isidentifier():
            raise ValueError("Invalid case name")
        a = rng.randrange(2)
        x, y = [normalize(folders[i]/(name+".wav")) for i in (a, 1-a)]
        pair = np.concatenate([x, np.zeros(11025), y])
        pcm = np.rint(pair*(30000/np.abs(pair).max())).astype(np.int16)
        if len(x) == len(y) and np.array_equal(pcm[:len(x)], pcm[-len(y):]):
            key["identical"].append(name)
        wavfile.write(output/(name+".wav"), 22050, pcm)
        key["first"][name] = a
    (output/"key.json").write_text(json.dumps(key, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "second", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=int, default=secrets.randbits(64))
    args = parser.parse_args()
    pairs(args.first, args.second, args.output, args.seed)
