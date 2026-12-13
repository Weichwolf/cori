#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Align the voiced word halves of frozen training readings to the inventory."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.expression_data import panel, WORK
from experiments.neural.transition_playback import reading, VALID, summarize
from inference.models.reading_expression import spans, inputs


def reference_words(name, group):
    if int(name.split("-")[0]) in VALID:
        raise ValueError("Training tracks only")
    a, b = group[0][0], group[-1][1]
    i, j = group[0][2], group[-1][3]
    with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as data:
        idx = data["idx"][a:b]
        hz = data["f0"][a:b]
        words = data["onset"][i:j].cumsum()[idx-i]-1
        return summarize(words, data["labels"][idx] != "#", 1200*np.log2(hz.clip(min=1)/194),
                         hz > 0, 10)


def collect(folder):
    silence = torch.load(WORK/"cadence-joint/ending/attention.pt", weights_only=True,
                         map_location="cpu")["vocab"]["#"]
    rows = []
    for key, (name, group, text, _) in panel(True).items():
        held = hashlib.sha256(name.encode()).digest()[0] < 51
        pred = reading(folder, key, silence)
        real = reference_words(name, group)
        mask = np.minimum(pred[:, 3:], real[:, 3:]) >= 2
        for ids, words, mark, dialogue in spans(text):
            if mask[ids].sum() < 2:
                continue
            x = inputs(words, mark, dialogue)
            values = np.column_stack([pred[ids, 1:3]/100, real[ids, 1:3]/100, mask[ids]])
            rows.append((held, torch.cat([x, torch.tensor(values, dtype=torch.float32)], 1)))
    for flag in (False, True):
        group = [x for h, x in rows if h == flag]
        print("inner" if flag else "fit", len(group), sum(len(x) for x in group), max(map(len, group)))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    torch.save(collect(args.folder/"ending"), args.folder/"targets.pt")
