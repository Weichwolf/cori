#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Score register, rhythm and vowel quality on frozen dialogue readings."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.style_targets import WORK, records, original, generated, difference, regions
from experiments.neural.transition_playback import paired, reference

FIELDS = ("early", "late", "pace", "tilt", "periodicity", "pitch", "duration")


def compare(folder, models, layout=False):
    from experiments.neural.style_data import dialogue_records
    data = (dialogue_records if layout else records)(WORK/"dash-joins", True)
    for key in data:
        for model in models:
            for ext in (".wav", ".npy"):
                if not (folder/model/(key+ext)).exists():
                    raise ValueError("Incomplete frozen panel")
    vocab = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")["vocab"]
    rows = []
    for key, record in data.items():
        reference(*record[:2], folder/(key+".wav"), WORK/"dash-joins")
        real = original(record, False)
        pred = {m: generated(folder/m, key, vocab) for m in models}
        mask = np.minimum.reduce([x[0][:, 3:] for x in (real, *pred.values())]) >= 2
        for a, b, cues in regions(record[2])[0]:
            valid = mask[a:b]
            if valid.sum() < 2:
                continue
            row = dict(key=key, start=a, end=b, quote=cues[0], tag=bool(cues[9] or cues[10]),
                       **{f: {} for f in FIELDS})
            for m, values in pred.items():
                delta = difference(real, values, a, b)
                if delta is None:
                    break
                r, p = real[0][a:b], values[0][a:b]
                pitch = abs(r[:, 1:3]-p[:, 1:3])[valid].mean()
                duration = abs(r[:, 0]-p[:, 0]).mean()
                for field, value in zip(FIELDS, [*delta, pitch, duration], strict=True):
                    row[field][m] = float(value)
            else:
                rows.append(row)
    (folder/"style.json").write_text(json.dumps(rows, indent=2))
    for name, group in (("all", rows), ("quote", [r for r in rows if r["quote"]]),
                        ("tag", [r for r in rows if r["tag"]]),
                        ("other", [r for r in rows if not r["quote"] and not r["tag"]])):
        print(name, len(group))
        for field in FIELDS:
            errors = np.array([list(r[field].values()) for r in group])
            print(field, abs(errors).mean(0).round(4), [paired(group, field, models[0], m)
                  for m in models[1:]] if name == "all" else "")
    for m in models[1:]:
        ordered = sorted(rows, key=lambda r: r["pitch"][m]-r["pitch"][models[0]])
        for r in (ordered[0], ordered[-1]):
            print(m, r["key"], r["start"], r["pitch"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("models", nargs="+")
    cli.add_argument("--layout", action="store_true")
    args = cli.parse_args()
    compare(args.folder, args.models, args.layout)
