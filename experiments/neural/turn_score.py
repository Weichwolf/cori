#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure aligned and audible gaps only after all text-driven playback is frozen."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.turn_playback import validation, WORK, word_clock
from experiments.neural.paragraph_playback import quiet
from experiments.neural.transition_playback import reference, paired, RATE, STEP
from inference.models.reading_turns import seams


def spans(folder, key, silence):
    x = np.load(folder/(key+".npy"))
    sr, y = wavfile.read(folder/(key+".wav"))
    if sr != RATE or len(y) != len(x)*STEP:
        raise ValueError("Inconsistent rendered audio")
    return word_clock(x), x[:, 2] != silence, y, sr, STEP/sr


def measure(data, index):
    words, active, wave, rate, hop = data
    first = np.flatnonzero(active & (words < index))[-1]+1
    last = np.flatnonzero(active & (words >= index))[0]
    start, stop = first*hop, last*hop
    return dict(ms=round((stop-start)*1000, 4),
                **{f"quiet{db}": quiet(wave, rate, start, stop, db) for db in (25, 30, 35)})


def collect(root, models):
    data = validation()
    for key in data:
        for m in models:
            for ext in (".wav", ".npy", ".gain.npy"):
                if not (root/m/(key+ext)).is_file():
                    raise ValueError(f"Missing frozen reading {m}/{key}{ext}")
    silence = torch.load(WORK/"inverted/attention.pt", map_location="cpu", weights_only=True)["vocab"]["#"]
    rows = []
    for key, (name, part, text, _) in data.items():
        rendered = [spans(root/m, key, silence) for m in models]
        work = WORK/"dash-joins"
        reference(name, part, root/(key+".wav"), work)
        a, b, i, j = part[0][0], part[-1][1], part[0][2], part[-1][3]
        with np.load(work/"control-all"/(name+".npz")) as ref:
            ids = ref["idx"][a:b]
            original = (ref["onset"][i:j].cumsum()[ids-i]-1, ref["labels"][ids] != "#",
                        ref["x"][a*160:b*160], 16000, .01)
        ends = np.cumsum([len(unit[4]) for unit in part])
        for k, cues, _ in seams(text):
            at = int(ends[k])
            target = measure(original, at)
            values = {m: measure(r, at) for m, r in zip(models, rendered)}
            errors = {field: {m: vals[field]-value for m, vals in values.items()}
                      for field, value in target.items()}
            rows.append(dict(key=key, at=at, text=text, mark=part[k][5], paragraph=cues[3],
                             change=cues[6], tag=bool(cues[7] or cues[8]), target=target, **errors))
    return rows


def report(rows, models):
    print("models", models)
    for field in ("ms", "quiet25", "quiet30", "quiet35"):
        errors = np.abs([[r[field][m] for m in models] for r in rows])
        print(field, len(rows), errors.mean(0).round(2), "median", np.median(errors, 0).round(2),
              "over 250", (errors > 250).sum(0))
        print([paired(rows, field, models[0], m) for m in models[1:]])
    for label in (".", "?", "!", "paragraph", "change", "tag"):
        subset = [r for r in rows if (r[label] if label in r else r["mark"] == label)]
        if subset:
            print(label, len(subset), np.abs([[r["ms"][m] for m in models] for r in subset]).mean(0).round(1))
    for m in models:
        print(m, "false long", sum(r["target"]["ms"] < 500 and r["target"]["ms"]+r["ms"][m] >= 900
                                  for r in rows), "missed long",
              sum(r["target"]["ms"] >= 900 and r["target"]["ms"]+r["ms"][m] < 500 for r in rows))
        if m != models[0]:
            ordered = sorted(rows, key=lambda r: abs(r["ms"][m])-abs(r["ms"][models[0]]))
            for r in (ordered[0], ordered[-1], max(rows, key=lambda r: abs(r["ms"][m]))):
                print(m, r["key"], r["at"], r["target"]["ms"], r["ms"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("models", nargs="+")
    args = cli.parse_args()
    rows = collect(args.root, args.models)
    (args.root/"scores.json").write_text(json.dumps(rows, indent=2))
    report(rows, args.models)
