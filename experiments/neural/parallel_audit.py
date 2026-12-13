#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Test pitch tracker sensitivity on the already scored frozen panel."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import parselmouth
from scipy.io import wavfile
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.parallel_data import panel, WORK
from experiments.neural.transition_playback import word_clock, summarize, STEP

FLOORS = (70, 85, 110)


def measurements(path, words, active, dt):
    rate, wave = wavfile.read(path)
    sound = parselmouth.Sound(wave.astype(float), rate)
    times = (np.arange(len(words))+.5)*dt
    values = []
    for floor in FLOORS:
        pitch = sound.to_pitch(.01, floor, 420)
        idx = np.rint((times-pitch.x1)/pitch.dx).astype(int).clip(0, pitch.n_frames-1)
        hz = pitch.selected_array["frequency"][idx]
        values.append(summarize(words, active, 1200*np.log2(hz.clip(min=1)/194), hz > 0, 1000*dt))
    return np.stack(values)


def audit(folder, silence):
    rows = json.loads((folder/"results.json").read_bytes())
    models = list(rows[0]["pause"])
    jumps = []
    keys = []
    for key, (name, group, _, _) in panel(False).items():
        a, b, i, j = group[0][0], group[-1][1], group[0][2], group[-1][3]
        with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as data:
            idx = data["idx"][a:b]
            words = data["onset"][i:j].cumsum()[idx-i]-1
            active = data["labels"][idx] != "#"
        values = [measurements(folder/(key+".wav"), words, active, .01)]
        for model in models:
            frames = np.load(folder/model/(key+".npy"))
            values.append(measurements(folder/model/(key+".wav"), word_clock(frames),
                                       frames[:, 2] != silence, STEP/22050))
        x = np.stack(values)
        for row in rows:
            if row["key"] != key:
                continue
            k = row["word"]
            if min(x[:, :, k, 3].min(), x[:, :, k-1, 4].min()) >= 2:
                jumps.append(x[:, :, k, 1]-x[:, :, k-1, 2])
                keys.append((key, k))
    data = np.stack(jumps)
    print("common", len(data), models, FLOORS)
    print("MAE", abs(data[:, 1:]-data[:, :1]).mean(0).round(1))
    for key, values in zip(keys, data, strict=True):
        if np.ptp(values, axis=1).max() > 200:
            print(key, "reference then models", values.round().astype(int).tolist())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    audit(args.folder, state["vocab"]["#"])
