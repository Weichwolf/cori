#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Prepare sentence features and pause, pitch, level and timing targets."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.fit.semantic_trials import WORK, check, VALID, labels
from experiments.neural.predicted_clock import passages
from inference.models.reading_phrasing import features


def inventory(work):
    units = json.loads((work/"clause-units.json").read_bytes())
    for name, rows in sorted(units.items()):
        track = int(name.split("-")[0])
        check(dict(id=name, track=track, role="inventory"))
        for group in passages(rows):
            yield name, track in VALID, group


def targets(data, a, b, words):
    frames, phones, hz, onset, wave = data
    starts = np.flatnonzero(onset[a:b])+a
    if len(starts) != len(words):
        raise ValueError("Inconsistent word alignment")
    edges = np.searchsorted(frames, [*starts,b])
    values = []
    for left, right in zip(edges, edges[1:]):
        if phones[frames[right-1]] == "#":
            right = max(left+1, np.searchsorted(frames, frames[right-1]))
        power = np.mean(wave[160*left:160*right].astype(float)**2)
        values.append([np.log(max(right-left,1)/20), np.log(power+1e-9)/2])
    values = np.asarray(values)
    values[:,1] -= np.median(values[:,1])
    for k, row in enumerate(labels(hz, frames, phones, starts, b), 2):
        yield [*row, *values[k-1], *values[k]]


def collect(work):
    blocks, parts, outcomes, groups, held, index = [], [], [], [], [], []
    prev_name = None
    def flush():
        x = features(parts, "cuda")
        if x is not None:
            blocks.append(x.cpu())
        parts.clear()
    for name, valid, group in inventory(work):
        if name != prev_name:
            with np.load(work/"control-all"/(name+".npz")) as d:
                data = d["idx"], d["labels"].tolist(), d["f0"], d["onset"], d["x"]
            prev_name = name
        prev = ""
        for start, _, a,b,words,mark,_ in group:
            parts.append((words,mark,prev))
            prev = mark
            if len(words) >= 4:
                y = list(targets(data,a,b,words))
                groups.extend([len(index)]*len(y))
                index.append((name,start,words))
                outcomes.extend(y)
                held.extend([valid]*len(y))
        if len(parts) >= 96:
            flush()
    if parts:
        flush()
    x = torch.cat(blocks)
    y = torch.tensor(np.asarray(outcomes),dtype=torch.float32)
    if len(x) != len(y) or not torch.isfinite(y).all():
        raise ValueError("Invalid targets")
    return x,y,torch.tensor(groups),torch.tensor(held),index


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    data = collect(WORK/"dash-joins")
    print(data[0].shape,data[1].shape,int(data[3].sum()))
    torch.save(data,args.output)
