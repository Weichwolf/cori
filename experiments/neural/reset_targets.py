#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure changes across sentence gaps in the original and in frozen synthesised audio."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import parselmouth
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.reset_data import inventory, WORK
from experiments.neural.turn_score import spans
from inference.cli import load_network
from inference.models.reading_resets import locations, sides, summary, features, analyze


def original(name, part):
    a, b, i, j = part[0][0], part[-1][1], part[0][2], part[-1][3]
    with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as data:
        idx = data["idx"][a:b]
        return (data["onset"][i:j].cumsum()[idx-i]-1, data["labels"][idx] != "#",
                data["x"][a*160:b*160], 16000, .01)


def acoustic(data, floor=85):
    words, _, wave, rate, hop = data
    signal = wave.astype(float)
    pitch = parselmouth.Sound(signal, rate).to_pitch(.01, floor, 420)
    times = (np.arange(len(words))+.5)*hop
    indices = np.rint((times-pitch.x1)/pitch.dx).astype(int).clip(0, pitch.n_frames-1)
    hz = pitch.selected_array["frequency"][indices]
    hop_samples = round(rate*hop)
    power = np.square(signal[:len(words)*hop_samples]).reshape(len(words), hop_samples).mean(1)
    return hz, power


def change(data, observations, left, index, right):
    words, speech, _, _, hop = data
    before, after = sides(words, speech, index, left, right, hop)
    hz, power = observations

    def edge(ids):
        voiced = hz[ids][hz[ids] > 0]
        cents = 1200*np.log2(voiced/194).mean() if len(voiced) >= 4 else np.nan
        return cents, 10*np.log10(power[ids].mean()+1e-12)

    pitch, db = np.subtract(edge(after), edge(before))
    return np.array([(after[0]-before[-1]-1)*hop*1000, pitch, db])


def collect(root, shards):
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    net = load_network(state).cuda()
    rows = []
    for n, (key, (name, part, text, _)) in enumerate(inventory().items()):
        folder = root/f"train-{n%shards}"
        # The renderer writes PCM last. Reject partial readings.
        if not (folder/(key+".wav")).is_file():
            raise ValueError(f"Missing frozen clip {key}")
        synth = spans(folder, key, state["vocab"]["#"])
        prosody = analyze(net, np.load(folder/(key+".npy")))
        ref = original(name, part)
        rendered, target = acoustic(synth), acoustic(ref)
        for left, at, right, cues in locations(text):
            base = change(synth, rendered, left, at, right)
            real = change(ref, target, left, at, right)
            a, b = sides(*synth[:2], at, left, right, synth[-1])
            x = features(cues, base[0], summary(prosody, a), summary(prosody, b))
            mask = np.isfinite(real) & np.isfinite(base)
            rows.append(dict(name=name, key=key, at=at, x=list(map(float, x)), mask=mask.tolist(),
                             delta=np.where(mask, real-base, 0.).tolist()))
        if n%200 == 0:
            print("passages", n, "seams", len(rows), flush=True)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--shards", type=int, default=1)
    args = cli.parse_args()
    torch.set_num_threads(1)
    rows = collect(args.root, args.shards)
    (args.root/"targets.json").write_text(json.dumps(rows, allow_nan=False))
    print("complete", len(rows))
