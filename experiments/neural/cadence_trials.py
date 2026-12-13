#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit bounded corrections to errors in actual free speech near pauses."""

import argparse
import copy
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.cadence_data import sample, WORK
from experiments.neural.relative_levels import energies
from experiments.neural.transition_playback import reading, reference, summarize, word_clock, VALID
from inference.models.reading_cadence import features, Cadence

CENTS = 1200/np.log(2)/10
UNITS = np.array([.2, CENTS, CENTS, 4.])


def targets(folder, key, record, silence, training):
    name, group, text, _ = record
    if (int(name.split("-")[0]) in VALID) == training:
        raise ValueError("Wrong partition")
    work = WORK/"dash-joins"
    frames = np.load(folder/(key+".npy"))
    ids = word_clock(frames)
    pause = (ids >= 0) & (frames[:, 2] == silence)
    x = features(text, np.bincount(ids[pause], minlength=ids[-1]+1))
    pred = reading(folder, key, silence)
    if training:
        a, b = group[0][0], group[-1][1]
        i, j = group[0][2], group[-1][3]
        with np.load(work/"control-all"/(name+".npz")) as data:
            idx = data["idx"][a:b]
            hz = data["f0"][a:b]
            words = data["onset"][i:j].cumsum()[idx-i]-1
            real = summarize(words, data["labels"][idx] != "#", 1200*np.log2(hz.clip(min=1)/194),
                             hz > 0, 10)
    else:
        real = reference(name, group, folder.parent/(key+".wav"), work)
    p, r = energies(work, record, folder, key, silence)
    level = r-p
    delta = np.column_stack([np.log(real[:, 0].clip(10)/pred[:, 0]), real[:, 1:3]-pred[:, 1:3],
                             level-np.median(level)])
    mask = np.ones_like(delta, dtype=bool)
    mask[:, 1:3] = np.minimum(real[:, 3:], pred[:, 3:]) >= 2
    return x, delta, mask


def collect(folder, silence):
    rows = []
    for key, record in sample(True).items():
        x, y, m = targets(folder, key, record, silence, True)
        keep = x[:, -2:].any(1)
        held = hashlib.sha256(record[0].encode()).digest()[0] < 51
        rows.append((x[keep], y[keep], m[keep], np.full(keep.sum(), held)))
    x, y, m, held = map(np.concatenate, zip(*rows))
    for side in (-1, -2):
        for flag in (False, True):
            select = (x[:, side] == 1) & (held == flag)
            print("before" if side == -1 else "after", "inner" if flag else "fit", select.sum(),
                  np.nanmedian(np.where(m, y, np.nan)[select], 0).round(3), flush=True)
    return [torch.as_tensor(arr, dtype=torch.float32) for arr in (x, y/UNITS, m, held)]


def fit(data, width, seed, steps, scale, refit=False):
    x, y, mask, held = data
    torch.manual_seed(seed)
    net = Cadence(width).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.015)
    weights = x.new_tensor(scale)
    train = mask if refit else mask*(1-held[:, None])
    valid = mask*held[:, None]
    history = {}
    for step in range(steps+1):
        out = net(x)*weights
        if not refit and step in (0, 5, 15, 40, 100):
            error = ((out-y).abs()*valid).sum(0)/valid.sum(0)
            history[step] = error.detach().cpu().numpy()
        if step == steps:
            break
        error = F.smooth_l1_loss(out, y, beta=.5, reduction="none")
        loss = ((error*train).sum(0)/train.sum(0)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return copy.deepcopy(net.cpu().state_dict()), history


def run(args):
    state = torch.load(WORK/"layout/attention.pt", weights_only=True, map_location="cpu")
    silence = state["vocab"]["#"]
    cache = args.folder/"targets.pt"
    if not cache.exists():
        torch.save(collect(args.folder/"layout", silence), cache)
    data = [v.cuda() for v in torch.load(cache, weights_only=True)]
    print("fit/inner", int((1-data[-1]).sum()), int(data[-1].sum()))
    args.output.mkdir()
    seeds = range(501, 505)
    for mode, width, scale in (("joint", 32, [1]*4), ("wide", 96, [1]*4),
                               ("tone", 32, [0, 1, 1, 0]), ("level", 32, [0, 0, 0, 1]),
                               ("pace", 32, [1, 0, 0, 0])):
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        trials = [fit(data, width, seed, 100, scale)[1] for seed in seeds]
        scores = {}
        for step in trials[0]:
            errors = np.mean([t[step] for t in trials], axis=0)
            scores[step] = np.mean(errors)
            print(mode, step, (errors*UNITS).round(4), round(scores[step], 5), flush=True)
        best = min(scores, key=scores.get)
        print(mode, "best", best, "seconds", round(time.perf_counter()-start, 2),
              "MiB", round(torch.cuda.max_memory_allocated()/2**20), flush=True)
        if best:
            states = [fit(data, width, seed, best, scale, True)[0] for seed in seeds]
            config = dict(width=width, states=states, scale=scale, silence=silence, steps=best)
            dest = args.output/mode
            dest.mkdir()
            model = dict(state, cadence=config, relative=dict(state["relative"], cadence=config))
            torch.save(model, dest/"attention.pt")


def combine(root):
    """Use separate early stopping times for pitch and level."""
    tone, level = [torch.load(root/m/"attention.pt", weights_only=True, map_location="cpu")
                   for m in ("tone", "level")]
    dest = root/"separate"
    dest.mkdir()
    torch.save(dict(tone, relative=level["relative"]), dest/"attention.pt")
    dest = root/"ending"
    dest.mkdir()
    pitch = dict(tone["cadence"], ending=True, scale=[0, 0, 1, 0])
    level = dict(level["cadence"], ending=True, scale=[0, 0, 0, 1])
    torch.save(dict(tone, cadence=pitch, relative=dict(tone["relative"], cadence=level)),
               dest/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    torch.set_num_threads(1)
    args = cli.parse_args()
    run(args)
    combine(args.output)
