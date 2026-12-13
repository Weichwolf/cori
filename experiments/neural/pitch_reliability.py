#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure pitch agreement only on training chapters, on the original word clock."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import parselmouth
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.predicted_clock import check, passages, VALID
from training.fit.prominence_trials import WORK, summarize


def alternate(sound, n, floor):
    pitch = sound.to_pitch(.01, floor, 420)
    ids = np.rint(((np.arange(n)+.5)/100-pitch.x1)/pitch.dx).astype(int)
    return pitch.selected_array["frequency"][ids.clip(0, pitch.n_frames-1)]


def agreement(hz, alternatives):
    cents = abs(1200*np.log2(alternatives.clip(min=1)/hz.clip(min=1)))
    return (alternatives > 0) & (cents <= 100)


def collect(path):
    units = json.loads((WORK/"clause-units.json").read_bytes())
    sums = np.zeros(5, dtype=np.int64)
    rows = []
    for index, (name, group) in enumerate(sorted(units.items())):
        track = int(name.split("-")[0])
        check(dict(id=name, track=track, role="inventory"))
        if track in VALID:
            rows.append(np.ones((sum(len(r[4]) for r in group), 5)))
            continue
        with np.load(WORK/"control-all"/(name+".npz")) as data:
            idx, hz, onset = data["idx"], data["f0"], data["onset"]
            speech = data["labels"][idx] != "#"
            sound = parselmouth.Sound(data["x"], 16000)
        other = np.stack([alternate(sound, len(hz), floor) for floor in (70, 110)])
        agree = agreement(hz, other)
        for part in passages(group):
            a, b, i, j = part[0][0], part[-1][1], part[0][2], part[-1][3]
            words = onset[i:j].cumsum()[idx[a:b]-i]-1
            valid = (words >= 0) & speech[a:b] & (hz[a:b] > 0)
            votes = agree[:, a:b].sum(0)
            sums[:3] += np.bincount(votes[valid], minlength=3)
            sums[3] += ((other[:, a:b] == 0).any(0) & valid).sum()
            distant = (other[:, a:b] > 0) & (abs(1200*np.log2(other[:, a:b].clip(min=1)/hz[a:b].clip(min=1))) > 600)
            sums[4] += (distant.any(0) & valid).sum()
            rows.append(summarize(words, speech[a:b], votes/2, valid, 10))
        if index%500 == 0:
            print(index, sums, flush=True)
    print("votes 0/1/2, missing, distant", sums)
    torch.save(torch.tensor(np.concatenate(rows), dtype=torch.float32), path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    collect(cli.parse_args().output)
