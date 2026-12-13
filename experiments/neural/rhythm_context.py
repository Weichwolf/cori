#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure how much the same clause changes in two real text contexts."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.rhythm_variation import pairs, WORK, freeze, spans, measure, original
from experiments.neural.paragraph_playback import records
from experiments.neural.transition_playback import RATE, STEP, write_pcm


def contexts():
    groups = pairs(json.loads((WORK/"dash-joins/clause-units.json").read_bytes()))
    index = {(name, row[0]): (key, i) for key, members in groups.items()
             for i, (name, row) in enumerate(members)}
    data, offsets = {}, {}
    for singles in (False, True):
        for record in records(WORK/"dash-joins", training=True, transitions=not singles, singles=singles):
            name, parts, _, _ = record
            start = 0
            for row in parts:
                size = len(row[4])
                if (name, row[0]) in index:
                    key, i = index[name, row[0]]
                    data[f"{key}-{i}"] = record
                    offsets[key, i] = start, size
                start += size
    if len(data) != 2*len(groups):
        raise ValueError("Incomplete contexts")
    return groups, data, offsets


def run(root, models):
    groups, data, offsets = contexts()
    root.mkdir()
    names = [m.name for m in models]
    for model in models:
        state = torch.load(model/"attention.pt", weights_only=True, map_location="cpu")
        freeze(state, data, root/model.name)
        print("frozen", model, len(data), flush=True)
    rows = []
    for key, group in groups.items():
        values = []
        for i, (name, row) in enumerate(group):
            start, count = offsets[key, i]
            words, active, wave, _, _ = original(name, [row])
            values.append(measure(wave.astype(float), words, active, 16000, 160, count))
            for m in names:
                words, active, wave, _, _ = spans(root/m, f"{key}-{i}", state["vocab"]["#"])
                ids = np.flatnonzero(active & (words >= start) & (words < start+count))
                a, b = ids[0], ids[-1]+1
                clip = wave[a*STEP:b*STEP].astype(float)/32768
                write_pcm(clip, root/f"{key}-{i}-{m}.wav", RATE)
                values.append(measure(clip, words[a:b]-start, active[a:b], RATE, STEP, count))
        _, pitch, duration, level = map(np.stack, zip(*values))
        mask = np.isfinite(pitch).all(0)
        result = dict(key=key)
        for field, x in (("pitch", 1200*np.log2(pitch[:, mask])), ("duration", duration), ("level", level)):
            first, second = np.split(x, 2)
            delta = second-first
            result[field] = delta.tolist()
        rows.append(result)
    (root/"changes.json").write_text(json.dumps(dict(models=names, rows=rows), allow_nan=False))
    print("reference", names)
    for field in ("pitch", "duration", "level"):
        x = np.concatenate([r[field] for r in rows], 1)
        print(field, x.shape[1], "median change", np.median(abs(x), 1).round(3),
              "change MAE", abs(x[1:]-x[0]).mean(1).round(3), "no-change MAE", round(abs(x[0]).mean(), 3),
              "correlations", np.corrcoef(x)[0, 1:].round(3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("models", type=Path, nargs="+")
    args = cli.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.models)
