#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure vowel register and voice quality on training inventory turns."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.fit.dialogue_trials import passages, check, VALID, masks, WORK
from experiments.neural.style_targets import timbre, VOWELS, regions
from experiments.neural.dialogue_scripts import insert


def scripts(work):
    units = json.loads((work/"clause-units.json").read_bytes())
    parts, docs = [], []
    for name, rows in sorted(units.items()):
        track = int(name.split("-")[0])
        check(dict(id=name, track=track, role="inventory"))
        for group in passages(rows):
            prev = ""
            for _, _, _, _, words, mark, _ in group:
                parts.append((words, mark, prev, track in VALID))
                prev = mark
            docs.append((name, track, group))
    flags = masks(work, parts).tolist()
    pos = 0
    for name, track, group in docs:
        n = sum(len(r[4]) for r in group)
        q = flags[pos:pos+n]
        pos += n
        if track in VALID:
            continue
        text = insert(" ".join(" ".join(r[4])+r[5] for r in group), q)
        yield name, track, group, text


def extract(work, name, group, text):
    a, b = group[0][0], group[-1][1]
    i, j = group[0][2], group[-1][3]
    with np.load(work/"control-all"/(name+".npz")) as data:
        idx = data["idx"][a:b]
        words = data["onset"][i:j].cumsum()[idx-i]-1
        wave = data["x"][160*a:160*b]
        f0 = data["f0"][a:b]
        vowel = np.array([p[0] in VOWELS for p in data["labels"][idx]]) & (words >= 0)
    ids, features = timbre(wave, words, vowel, 160, 16000)
    energy = 10*np.log10((wave.reshape(-1, 160)**2).mean(1)[vowel]+1e-12)
    pitch = f0[vowel]
    rows, _ = regions(text)
    if rows[-1][1] != words[-1]+1:
        raise ValueError("Turn clock mismatch")
    for n, (l, r, cues) in enumerate(rows):
        mask = (ids >= l) & (ids < r)
        voiced = pitch[mask & (pitch > 0)]
        if mask.sum() < 12 or len(voiced) < 6:
            continue
        y = [1200*np.log2(np.median(voiced)/194), np.median(energy[mask]),
             *np.median(features[mask], axis=0)]
        left, right = np.searchsorted(words, [l, r])+a
        yield dict(name=name, start=int(left), end=int(right), text=text, turn=n,
                   y=list(map(float, y)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    work = WORK/"dash-joins"
    records = []
    for count, (name, track, group, text) in enumerate(scripts(work), 1):
        records.extend(extract(work, name, group, text))
        if count%1000 == 0:
            print(count, len(records), flush=True)
    print("training turns", len(records))
    args.output.write_text(json.dumps(records, allow_nan=False))
