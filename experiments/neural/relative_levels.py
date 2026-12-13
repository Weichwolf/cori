#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure reporting voice contrast on frozen text-only readings."""

import argparse
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.transition_playback import WORK, scripts, freeze, word_clock, STEP, VALID
from inference.models.reading_dialogue import attribution


def levels(wave, words, active, hop, size):
    energy = np.square(wave[:len(words)*hop].astype(float)).reshape(-1, hop).mean(1)
    mask = active & (words >= 0)
    counts = np.bincount(words[mask], minlength=size)
    if not counts.all() or len(counts) != size:
        raise ValueError("Inconsistent word alignment")
    return 10*np.log10(np.bincount(words[mask], energy[mask])/counts+1e-12)


def energies(work, record, folder, key, silence):
    name, part, text, q = record
    frames = np.load(folder/(key+".npy"))
    _, wave = wavfile.read(folder/(key+".wav"))
    pred = levels(wave, word_clock(frames), frames[:, 2] != silence, STEP, len(q))
    a, b, i, j = part[0][0], part[-1][1], part[0][2], part[-1][3]
    with np.load(work/"control-all"/(name+".npz")) as data:
        idx = data["idx"][a:b]
        words = data["onset"][i:j].cumsum()[idx-i]-1
        real = levels(data["x"][a*160:b*160], words, data["labels"][idx] != "#", 160, len(q))
    return pred, real


def observations(work, record, folder, key, silence):
    name, part, text, q = record
    pred, real = energies(work, record, folder, key, silence)
    tokens = [word for row in part for word in row[4]]
    for k in np.flatnonzero(q[1:] != q[:-1])+1:
        n = 2 if k+1 < len(q) and q[k+1] == q[k] else 1
        m = 2 if k >= 2 and q[k-2] == q[k-1] else 1
        def jump(x):
            return x[k:k+n].mean()-x[k-m:k].mean()
        label = "entry" if q[k] else "tag" if attribution(tokens[k:]) else "other"
        yield label, jump(real), jump(pred), key


def records(work, held):
    return {f"{name}-{part[0][0]}": (name, part, text, q)
            for name, part, text, q in scripts(work, include_train=True)
            if (int(name.split("-")[0]) in VALID) == held}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--held", action="store_true")
    cli.add_argument("--freeze", action="store_true")
    cli.add_argument("--compare", type=Path, nargs="+")
    args = cli.parse_args()
    torch.set_num_threads(1)
    work = WORK/"dash-joins"
    state = torch.load(WORK/"attribution/attention.pt", weights_only=True, map_location="cpu")
    data = records(work, args.held)
    if args.freeze:
        freeze(state, data, args.folder)
    rows = [r for k, v in data.items() for r in observations(work, v, args.folder, k, state["vocab"]["#"])]
    for label in ("entry", "tag", "other"):
        x = np.array([[r, p, r-p, abs(r-p)] for l, r, p, k in rows if l == label])
        print(label, len(x), x.mean(0).round(2), np.median(x, 0).round(2))
        if args.held and label == "tag":
            print([(k, round(float(r-p), 1)) for l, r, p, k in rows if l == label])

    if args.compare:
        from experiments.neural.transition_playback import paired
        for folder in args.compare:
            alt = [r for k, v in data.items() for r in observations(work, v, folder, k, state["vocab"]["#"])]
            errors = []
            for (label, r, p, key), (other, t, y, name) in zip(rows, alt, strict=True):
                if (label, r, key) != (other, t, name):
                    raise ValueError("Inconsistent comparison")
                errors.append(dict(key=key, label=label, db=dict(base=r-p, model=r-y)))
            for label in ("entry", "tag", "other", "all"):
                sub = [e for e in errors if label in ("all", e["label"])]
                print(folder.name, label, np.mean([abs(e["db"]["model"]) for e in sub]).round(2),
                      paired(sub, "db", "base", "model"))
            worst = max(errors, key=lambda e: abs(e["db"]["model"])-abs(e["db"]["base"]))
            print("largest regression", worst)
