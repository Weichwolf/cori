#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Extract complete training turns and their aligned pitch targets."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.register_data import WORK, scripts
from inference.models.reading_modes import layout, describe
from inference.models.reading_inflection import LIMIT, inputs
from inference.models.reading_prominence import summarize


def examples(work):
    for name, track, group, text in scripts(work):
        units = layout(text)
        a, b = group[0][0], group[-1][1]
        i, j = group[0][2], group[-1][3]
        with np.load(work/"control-all"/(name+".npz")) as data:
            idx = data["idx"][a:b]
            words = data["onset"][i:j].cumsum()[idx-i]-1
            hz = data["f0"][a:b]
            speech = data["labels"][idx] != "#"
        clock = summarize(words, speech, 1200*np.log2(hz.clip(min=1)/194), hz > 0, 10)
        for k, (l, r, flags, *_) in enumerate(units):
            if r-l > LIMIT:
                continue
            y = clock[l:r, 1:3]
            valid = clock[l:r, 3:] >= 2
            if valid.sum() < 2:
                continue
            yield track, describe(units, k), np.where(valid, y, np.nan)


def build(root):
    rows = sorted(examples(WORK/"dash-joins"), key=lambda r: len(r[1][1]))
    print(len(rows), "turns", flush=True)
    blocks = []
    for i in range(0, len(rows), 32):
        batch = rows[i:i+32]
        x = inputs([r[1] for r in batch], "cuda")
        for h, (_, _, y) in zip(x, batch, strict=True):
            if len(h) != len(y):
                raise ValueError("Mismatched word clock")
        blocks.append(torch.cat(x).cpu())
    tracks, _, ys = zip(*rows)
    data = dict(x=torch.cat(blocks), y=torch.tensor(np.concatenate(ys), dtype=torch.float32),
                lengths=list(map(len, ys)), tracks=torch.tensor(tracks))
    print(data["x"].shape, flush=True)
    torch.save(data, root/"turns.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    torch.set_num_threads(1)
    build(cli.parse_args().root)
