#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure decoded pitch movement at common voiced points and make listening panels."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.inflection_render import panels, MODELS, WORK, layout, alternatives
from experiments.neural.transition_playback import word_clock, STEP, RATE, reading, summarize, VALID
from experiments.evaluation.listening_pairs import normalize
from inference.models.reading_inflection import LIMIT


def errors(values):
    """Compare global pitch, shape, span and peak location only on common support."""
    mask = (values[:, :, 3:] >= 2).all(0)
    if mask.sum() < 2:
        return None
    pitches = values[:, :, 1:3][:, mask]
    delta = pitches[1:]-pitches[0]
    shape = delta-delta.mean(1, keepdims=True)
    spans = np.ptp(pitches, axis=1)
    peak = np.nonzero(mask)[0][pitches.argmax(1)]
    return np.stack([abs(delta).mean(1), abs(shape).mean(1), abs(spans[1:]-spans[0]),
                     (peak[1:] == peak[0]).astype(float), spans[1:]], 1)


def measure(folder, data, training, silence):
    for key in data:
        for m in MODELS:
            if not all((folder/m/(key+ext)).is_file() for ext in (".wav", ".npy")):
                raise ValueError("Missing frozen predictions")
    for key, (name, group, text, _) in data.items():
        track = int(name.split("-")[0])
        if (track in VALID) == training:
            raise ValueError("Wrong panel")
        a, b = group[0][0], group[-1][1]
        i, j = group[0][2], group[-1][3]
        with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as d:
            idx = d["idx"][a:b]
            words = d["onset"][i:j].cumsum()[idx-i]-1
            hz = d["f0"][a:b]
            real = summarize(words, d["labels"][idx] != "#", 1200*np.log2(hz.clip(min=1)/194),
                             hz > 0, 10)
            wave = resample_poly(d["x"][160*a:160*b], 441, 320)
        wavfile.write(folder/(key+".wav"), RATE, np.rint(wave.clip(-1, 1)*32767).astype(np.int16))
        values = np.stack([real]+[reading(folder/m, key, silence) for m in MODELS])
        units = layout(text)
        indices = ([k for k, _, _ in alternatives(units)] if training else
                   [k for k, u in enumerate(units) if u[2][0]])
        for n in indices:
            l, r = units[n][:2]
            if r-l > LIMIT:
                continue
            score = errors(values[:, l:r])
            if score is None:
                continue
            panel = f"{key}-{n}-panel.wav"
            clips = []
            for m in ("", *MODELS):
                ids = word_clock(np.load(folder/m/(key+".npy"))) if m else words
                start = round(np.searchsorted(ids, l)*(STEP if m else RATE*.01))
                x = normalize(folder/m/(key+".wav"))
                clips.extend([x[max(0, start-1500):start+3*RATE], np.zeros(5500)])
            out = np.concatenate(clips)
            wavfile.write(folder/panel, RATE, (30000*out/abs(out).max()).astype(np.int16))
            yield dict(panel=panel, track=track, words=r-l, score=score.tolist(),
                       support=(values[:, l:r, 3:] >= 2).sum((1, 2)).tolist())


def report(rows):
    y = np.array([r["score"] for r in rows])
    print(len(rows), "support", np.sum([r["support"] for r in rows], 0))
    print("absolute, shape, span error, peak hit, predicted span", y.mean(0).round(3))
    print("multiword", y[[r["words"] > 1 for r in rows]].mean(0).round(3))
    tracks = np.array([r["track"] for r in rows])
    ids = np.unique(tracks)
    by_track = np.stack([y[tracks == t].sum(0) for t in ids])
    draws = np.random.default_rng(766).integers(len(ids), size=(10000, len(ids)))
    counts = np.array([sum(tracks == t) for t in ids])[draws].sum(1)
    means = by_track[draws].sum(1)/counts[:, None, None]
    print("chapter intervals", np.percentile(means[:, 1:]-means[:, :1], [2.5, 97.5], 0).round(2))
    for model in (1, 2):
        order = np.argsort(y[:, model, 1]-y[:, 0, 1])
        print(MODELS[model], rows[order[0]]["panel"], rows[order[-1]]["panel"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    root = cli.parse_args().root
    silence = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")["vocab"]["#"]
    calls = []
    for fold, data in panels():
        folder = root/f"fold{fold}"
        rows = list(measure(folder, data, fold >= 0, silence))
        (folder/"metrics.json").write_text(json.dumps(rows, allow_nan=False))
        if fold >= 0:
            calls.extend(rows)
        else:
            report(calls)
            report(rows)
