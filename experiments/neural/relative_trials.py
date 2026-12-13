#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit narration level changes from frozen inventory waveform errors."""

import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.relative_levels import energies, records, WORK, VALID
from inference.models.reading_relative import spans, Relative


def examples(folder, silence, *, inverted=False):
    work = WORK/"dash-joins"
    rows = []
    for key, record in records(work, False).items():
        name, _, text, _ = record
        if int(name.split("-")[0]) in VALID:
            raise ValueError("Training only")
        dev = hashlib.sha256(name.encode()).digest()[0] < 51
        pred, real = energies(work, record, folder, key, silence)
        error = real-pred
        for start, k, end, cues in spans(text, inverted=inverted):
            target = error[k:end]-error[start:k].mean()
            rows.append([*cues, dev, end-k, *np.pad(target, (0, 6-len(target)))])
    return torch.tensor(np.array(rows), dtype=torch.float32, device="cuda")


def fit(data, width, seed, full, tags, steps=100):
    torch.manual_seed(seed)
    net = Relative(width).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.015)
    mask = torch.arange(6, device="cuda")[None] < data[:, 9:10]
    train = mask & ((data[:, 8:9] == 0) | full)
    test = mask & (data[:, 8:9] == 1)
    tagged = test & (data[:, :1] == 1)
    if tags:
        train = train & (data[:, :1] == 1)
        test = tagged
    curve = []
    for epoch in range(steps+1):
        pred = net(data[:, :8])
        error = smooth_l1_loss(pred, data[:, 10:], beta=2, reduction="none")
        if epoch in (0, 10, 25, 50, 100):
            delta = (pred.detach().clamp(max=0)-data[:, 10:]).abs()
            curve.append(torch.stack([(delta*m).sum()/m.sum() for m in (train, test, tagged)]))
        if epoch == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        ((error*train).sum()/train.sum()).backward()
        optimizer.step()
    return torch.stack(curve), {k: v.cpu() for k, v in net.state_dict().items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    parent = torch.load(WORK/"attribution/attention.pt", weights_only=True, map_location="cpu")
    data = examples(args.frozen, parent["vocab"]["#"])
    print("exits, tags, inner held, inner held tags", len(data), data[:, 0].sum().item(),
          data[:, 8].sum().item(), (data[:, 8]*data[:, 0]).sum().item())
    for tags in (True, False):
        subset = data[data[:, 0] == 1] if tags else data
        print("mean dB", tags, [round(float(subset[subset[:, 9] > i, 10+i].mean()), 2) for i in range(6)])
    for mode, width, tags in (("tag", 4, True), ("small", 4, False), ("wide", 32, False)):
        start = time.monotonic()
        for full in (False, True):
            curves, weights = zip(*(fit(data, width, seed, full, tags) for seed in range(471, 475)))
            if not full:
                print(mode, torch.stack(curves).mean(0).cpu().numpy().round(3))
        print(mode, round(time.monotonic()-start, 2), torch.cuda.max_memory_allocated()/2**20)
        folder = args.output/mode
        folder.mkdir(parents=True)
        config = dict(width=width, tags=tags, states=list(weights))
        torch.save(dict(parent, relative=config), folder/"attention.pt")

        if mode == "small":
            selected = args.output/"selected"
            selected.mkdir()
            torch.save(dict(parent, relative=dict(config, tags=True)), selected/"attention.pt")
