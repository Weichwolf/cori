#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze and compare the same three words in two held passage contexts."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.history_data import pairs
from experiments.neural.rhythm_context import WORK, records, freeze, original, spans, measure, write_pcm


def panel():
    multi = list(records(WORK/"dash-joins", training=True, transitions=True))
    single = list(records(WORK/"dash-joins", training=True, transitions=False, singles=True))
    seq = sorted(multi[::2]+multi[1::2]+single, key=lambda r: r[0])
    items = [(name, [(r[4], r[5]) for r in group], None) for name, group, _, _ in seq]

    def phrase(pair):
        i, j = pair[0]
        return " ".join([w for words, _ in items[i][1] for w in words][j:j+3])

    held = sorted(pairs(items)[2], key=lambda p: hashlib.sha256(phrase(p).encode()).digest())[:96]
    data = {str(i): seq[i] for pair in held for i, _ in pair}
    return [[list(t) for t in pair] for pair in held], data


def extract(data, offset, path):
    words, active, wave, rate, hop = data
    step = round(rate*hop)
    idx = np.flatnonzero(active & (words >= offset) & (words < offset+3))
    a, b = idx[0], idx[-1]+1
    clip = wave[a*step:b*step].astype(float)
    if wave.dtype == np.int16:
        clip /= 32768
    write_pcm(clip/max(abs(clip).max(), .001)*.8, path, rate)
    return measure(clip, words[a:b]-offset, active[a:b], rate, step, 3)


def verify(folder, held, keys):
    if json.loads((folder/"complete.json").read_text()) != held:
        raise ValueError("Inconsistent panel")
    for key in keys:
        for suffix in (".wav", ".npy", ".gain.npy"):
            if not (folder/(key+suffix)).is_file():
                raise ValueError(f"Incomplete panel at {folder}/{key}{suffix}")


def score(root, models, held, data):
    names = [m.name for m in models]
    for m in names:
        verify(root/m, held, data)
    silence = torch.load(models[0]/"attention.pt", weights_only=True, map_location="cpu")["vocab"]["#"]
    rows = []
    for k, pair in enumerate(held):
        values = []
        for j, (i, offset) in enumerate(pair):
            name, group, _, _ = data[str(i)]
            values.append(extract(original(name, group), offset, root/f"{k}-{j}-ref.wav"))
            for m in names:
                values.append(extract(spans(root/m, str(i), silence), offset, root/f"{k}-{j}-{m}.wav"))
        _, pitch, duration, level = map(np.stack, zip(*values))
        mask = np.isfinite(pitch).all(0)
        row = {}
        for field, x in (("pitch", 1200*np.log2(pitch[:, mask])), ("duration", duration), ("level", level)):
            first, second = np.split(x, 2)
            row[field] = (second-first).tolist()
        rows.append(row)
    (root/"changes.json").write_text(json.dumps(dict(models=names, rows=rows), allow_nan=False))
    report(names, rows)


def report(names, rows):
    print("reference", names)
    for field, threshold in (("pitch", 100), ("duration", 30), ("level", 2)):
        chunks = [np.array(r[field]) for r in rows]
        x = np.concatenate(chunks, 1)
        mask = abs(x[0]) >= threshold
        direction = (.5+.5*np.sign(x[1:, mask]*x[0, mask])).mean(1)
        losses = np.stack([abs(c[1:]-c[0]).sum(1) for c in chunks])
        counts = np.array([c.shape[1] for c in chunks])
        ids = np.random.default_rng(661).integers(len(rows), size=(5000, len(rows)))
        boot = losses[ids].sum(1)/counts[ids].sum(1)[:, None]
        print(field, x.shape[1], "median change", np.median(abs(x), 1).round(3),
              "change MAE", abs(x-x[0]).mean(1).round(3), "zero", round(abs(x[0]).mean(), 3),
              "correlation", np.corrcoef(x)[0, 1:].round(3), "direction", mask.sum(), direction.round(3),
              "95% vs first", np.percentile(boot-boot[:, :1], [2.5, 97.5], 0).round(3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("models", type=Path, nargs="+")
    cli.add_argument("--freeze", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    held, data = panel()
    print(len(held), len(data), flush=True)
    if args.freeze:
        for model in args.models:
            state = torch.load(model/"attention.pt", weights_only=True, map_location="cpu")
            freeze(state, data, args.root/model.name)
            (args.root/model.name/"complete.json").write_text(json.dumps(held))
    else:
        score(args.root, args.models, held, data)
