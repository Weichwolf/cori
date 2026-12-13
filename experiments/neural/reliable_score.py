#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Score every shared voiced half on frozen audio at multiple pitch floors."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.cadence_data import sample, WORK
from experiments.neural.transition_playback import paired, word_clock, reference, STEP, RATE
from experiments.neural.parallel_audit import measurements, FLOORS


def movement(values, valid, group):
    """Measure contrast on the same words for every speaker and reading."""
    available = valid.any(1)
    pitch = (values*valid).sum(2)/valid.sum(1).clip(min=1)
    delta = pitch[1:]-pitch[0]
    adjacent = available[1:] & available[:-1]
    steps = abs(np.diff(delta)[:, adjacent])
    centred = []
    for indices in np.split(np.arange(len(available)), np.cumsum([len(r[4]) for r in group])[:-1]):
        part = delta[:, indices[available[indices]]]
        if part.shape[1] >= 2:
            centred.append(abs(part-part.mean(1, keepdims=True)))
    return {"step": steps, "clause": np.concatenate(centred, 1) if centred else steps[:, :0]}


def compare(root, names, *, remainder=False, retimed=False, shape=False):
    panel = sample(False, remainder)
    for key in panel:
        for name in names:
            for ext in (".wav", ".npy"):
                if not (root/name/(key+ext)).is_file():
                    raise ValueError("Freeze the complete panel before scoring")
    silence = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")["vocab"]["#"]
    results = []
    contours = {}
    for key, (clip, group, text, _) in panel.items():
        reference(clip, group, root/(key+".wav"), WORK/"dash-joins")
        a, b, i, j = group[0][0], group[-1][1], group[0][2], group[-1][3]
        with np.load(WORK/"dash-joins/control-all"/(clip+".npz")) as data:
            idx = data["idx"][a:b]
            words = data["onset"][i:j].cumsum()[idx-i]-1
            active = data["labels"][idx] != "#"
        values = [measurements(root/(key+".wav"), words, active, .01)]
        clock = None
        for name in names:
            frames = np.load(root/name/(key+".npy"))
            phone_clock = frames[:, :8]
            if retimed:
                starts = frames[:, -1] < -1+2/(7*np.exp(frames[:, -2]))
                phone_clock = phone_clock[starts]
            if clock is not None and not np.array_equal(clock, phone_clock):
                raise ValueError("Clock changed")
            clock = phone_clock
            values.append(measurements(root/name/(key+".wav"), word_clock(frames),
                                       frames[:, 2] != silence, STEP/RATE))
        x = np.stack(values)
        for h, floor in enumerate(FLOORS):
            valid = (x[:, h, :, 3:] >= 2).all(0)
            if shape and floor == 85:
                from experiments.neural.shape_metrics import evaluate
                contours[key] = evaluate(x[:, h, :, 1:3], valid, [len(r[4]) for r in group])
            pitch = x[:, h, :, 1:3][:, valid]
            if pitch.shape[1] < 6:
                continue
            mae = abs(pitch[1:]-pitch[0]).mean(1)
            spread = pitch.std(1)
            local = movement(x[:, h, :, 1:3], valid, group)
            extra = {k: dict(zip(names, v.mean(1))) if v.shape[1] else {} for k, v in local.items()}
            results.append(dict(**extra, key=key, floor=floor, halves=int(valid.sum()), original=float(spread[0]),
                                pitch=dict(zip(names, mae)), spread=dict(zip(names, spread[1:])),
                                error=dict(zip(names, abs(spread[1:]-spread[0])))))
    if shape:
        from experiments.neural.shape_metrics import report
        (root/"shape.json").write_text(json.dumps(dict(models=names, results=contours), allow_nan=False))
        report(contours, names)
    (root/"scores.json").write_text(json.dumps(results, indent=2))
    for floor in FLOORS:
        rows = [r for r in results if r["floor"] == floor]
        print(floor, len(rows), sum(r["halves"] for r in rows), "reference spread",
              round(np.mean([r["original"] for r in rows]), 2))
        for field in ("pitch", "spread", "error"):
            print(field, np.mean([list(r[field].values()) for r in rows], 0).round(2))
            if field != "spread":
                print([paired(rows, field, names[0], m) for m in names[1:]])
        for field in ("step", "clause"):
            sub = [r for r in rows if r[field]]
            if sub:
                print(field, len(sub), np.mean([list(r[field].values()) for r in sub], 0).round(2),
                      [paired(sub, field, names[0], m) for m in names[1:]])
        if "plain" in names:
            for m in names:
                if m not in ("plain", names[0]):
                    print("against plain", m, paired(rows, "pitch", "plain", m))
        if floor == 85:
            for name in names[1:]:
                order = sorted(rows, key=lambda r: r["pitch"][name]-r["pitch"][names[0]])
                for r in (order[0], order[-1]):
                    print(name, r["key"], r["pitch"], panel[r["key"]][2])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("models", nargs="+")
    cli.add_argument("--remainder", action="store_true")
    cli.add_argument("--retimed", action="store_true", help="Require matching phones while allowing new lengths")
    cli.add_argument("--shape", action="store_true", help="Also measure within-clause motion at 85 Hz")
    args = cli.parse_args()
    compare(args.root, args.models, remainder=args.remainder, retimed=args.retimed, shape=args.shape)
