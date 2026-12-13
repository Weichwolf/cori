#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare shared pitch contours on frozen readings of expressive sentences."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.expression_data import panel, WORK
from experiments.neural.transition_playback import reference, reading, paired
from inference.models.reading_expression import spans


def score(folder, models):
    data = panel(False)
    for key in data:
        for model in models:
            for ext in (".npy", ".wav"):
                if not (folder/model/(key+ext)).exists():
                    raise ValueError("Freeze every validation arm before scoring")
    silence = torch.load(WORK/"cadence-joint/ending/attention.pt", weights_only=True,
                         map_location="cpu")["vocab"]["#"]
    rows = []
    for key, (name, group, text, _) in data.items():
        ref = reference(name, group, folder/(key+".wav"), WORK/"dash-joins")
        pred = {m: reading(folder/m, key, silence) for m in models}
        if any(not np.array_equal(v[:, 0], pred[models[0]][:, 0]) for v in pred.values()):
            raise ValueError("Timing changed in a pitch-only trial")
        mask = np.minimum.reduce([v[:, 3:] for v in [ref, *pred.values()]]) >= 2
        for ids, words, mark, dialogue in spans(text):
            valid = mask[ids]
            if valid.sum() < 2:
                continue
            y = ref[ids, 1:3][valid]
            row = dict(key=key, start=int(ids[0]), mark=mark, dialogue=bool(dialogue), text=" ".join(words),
                       pitch={}, spread={}, onset={}, deviation={"original": float(y.std())},
                       pace=float(np.mean(abs(ref[ids, 0]-pred[models[0]][ids, 0]))))
            for m, values in pred.items():
                p = values[ids, 1:3][valid]
                row["pitch"][m] = float(abs(p-y).mean())
                row["spread"][m] = float(abs(p.std()-y.std()))
                row["onset"][m] = float(abs(p[0]-y[0]))
                row["deviation"][m] = float(p.std())
            rows.append(row)
    (folder/"scores.json").write_text(json.dumps(rows, indent=2))
    for label in ("all", "?", "!", "dialogue", "narration"):
        group = [r for r in rows if label in ("all", r["mark"], "dialogue" if r["dialogue"] else "narration")]
        print(label, len(group), "word MAE ms", round(np.mean([r["pace"] for r in group]), 1))
        for field in ("pitch", "spread", "onset", "deviation"):
            print(field, np.mean([list(r[field].values()) for r in group], 0).round(2),
                  [paired(group, field, models[0], m) for m in models[1:]] if label == "all" and field != "deviation" else "")
    for m in models[1:]:
        order = sorted(rows, key=lambda r: r["pitch"][m]-r["pitch"][models[0]])
        for r in (order[0], order[-1]):
            print(m, r["key"], r["text"], r["pitch"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("models", nargs="+")
    args = cli.parse_args()
    score(args.folder, args.models)
