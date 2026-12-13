#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Estimate pitch encoded in mel spectra with a natural speech probe."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.response_data import WORK, sample, inner, STEP, RATE, VALID


def network():
    return nn.Sequential(nn.Linear(240, 192), nn.SiLU(), nn.Linear(192, 96), nn.SiLU(),
                         nn.Linear(96, 1))


def context(mel):
    """Three consecutive spectra with edge replication."""
    x = (mel.float()+6)/2
    return torch.cat((torch.cat((x[..., :1, :], x[..., :-1, :]), -2),
                      x, torch.cat((x[..., 1:, :], x[..., -1:, :]), -2)), -1)


def original(name, part):
    if int(name.split("-")[0]) in VALID:
        raise ValueError("Training inventory only")
    work = WORK/"dash-joins"
    a, b, i, j = part[0][0], part[-1][1], part[0][2], part[-1][3]
    with np.load(work/"control-all"/(name+".npz")) as data:
        idx = data["idx"][a:b]
        hz = data["f0"][a:b]
        speech = data["labels"][idx] != "#"
        words = data["onset"][i:j].cumsum()[idx-i]-1
    return words, speech, hz


def data():
    work = WORK/"dash-joins"
    rows = []
    for name, part, _, _ in sample(True).values():
        mel = np.load(work/"mel22"/(name+".npy"))
        words, speech, hz = original(name, part)
        ids = np.arange(len(mel))*STEP*100/RATE-part[0][0]
        idx = ids.astype(int).clip(0, len(hz)-1)
        valid = (ids >= 0) & (ids < len(hz)) & speech[idx] & (hz[idx] > 0) & (words[idx] >= 0)
        x = context(torch.from_numpy(mel))[valid]
        y = torch.from_numpy(1200*np.log2(hz[idx[valid]]/194))
        rows.append((x, y, torch.full((len(x),), inner(name))))
    return [torch.cat(v).cuda() for v in zip(*rows)]


def fit(path):
    x, y, held = data()
    train = torch.where(~held)[0]
    print("frames", len(train), int(held.sum()))
    states = []
    for seed in (571, 572):
        torch.manual_seed(seed)
        net = network().cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=.002, fused=True)
        for step in range(1, 1601):
            ids = train[torch.randint(len(train), (1024,), device="cuda")]
            loss = F.smooth_l1_loss(net(x[ids]).flatten(), y[ids]/300, beta=.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step in (100, 400, 800, 1600):
                with torch.no_grad():
                    err = (net(x[held]).flatten()*300-y[held]).abs()
                    print(seed, step, float(err.mean()), float(err.median()), flush=True)
        states.append(net.cpu().state_dict())
    torch.save(states, path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    torch.set_num_threads(1)
    fit(cli.parse_args().output)
