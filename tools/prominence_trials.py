#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Learn small context-dependent adjustments to the reader's word timing and pitch."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cori import WORK
from control_net import VALID
from tools.predicted_clock import prepare
from vocoder import STEP, RATE


def summarize(words, speech, pitch, voiced, interval):
    """Word durations in ms and mean log pitch on each voiced half."""
    keep = speech & (words >= 0)
    n = int(words[-1])+1
    duration = np.bincount(words[keep], minlength=n)*interval
    active = keep & voiced
    ids = words[active]
    left, right = np.searchsorted(ids, ids), np.searchsorted(ids, ids, side="right")
    half = ids*2+(2*np.arange(len(ids)) >= left+right)
    count = np.bincount(half, minlength=2*n)
    total = np.bincount(half, weights=pitch[active], minlength=2*n)
    return np.column_stack([duration, (total/count.clip(min=1)).reshape(n, 2), count.reshape(n, 2)])


def examples(state):
    clauses, rows = [], []

    def collect(name, part, words, speech, predicted, active, labels, sound, hz):
        held = int(name.split("-")[0]) in VALID
        pred = summarize(words, speech, predicted, active, 1000*STEP/RATE)
        real = summarize(labels, sound, np.log(hz.clip(min=1)/194)*5, hz > 0, 10)
        previous = ""
        for _, _, _, _, tokens, mark, _ in part:
            clauses.append((tokens, mark, previous, held))
            previous = mark
        rows.append(np.column_stack([pred, real]))

    prepare(WORK, state, collect)
    return clauses, torch.tensor(np.concatenate(rows), dtype=torch.float32)


def features(parts, rows):
    from reading_prominence import inputs
    x, groups, held = [], [], []
    offset = 0
    for i in range(0, len(parts), 128):
        batch = parts[i:i+128]
        start = offset
        for words, _, _, valid in batch:
            groups.append((offset, len(words)))
            held.append(valid)
            offset += len(words)
        x.append(inputs([p[:3] for p in batch], rows[start:offset, 0].cuda(), True))
    if offset != len(rows):
        raise ValueError("Inconsistent word counts")
    return torch.cat(x), torch.tensor(groups), torch.tensor(held), rows.cuda()


def objective(rows, output):
    """Scale 20% log duration and roughly 170 cents to one loss unit."""
    valid = (rows[..., 0] > 0) & (rows[..., 5] > 0)
    mask = valid[..., None] & (rows[..., 3:5] >= 2) & (rows[..., 8:10] >= 2)
    ratio = (rows[..., 5].clamp_min(1)/rows[..., 0].clamp_min(1)).log()
    timing = output[..., 0]*.2
    shift = output[..., 1:]*.5
    delta = rows[..., 1:3]+shift-rows[..., 6:8]
    term = torch.nn.functional.smooth_l1_loss
    a = (term(timing, ratio, reduction="none", beta=.10)*valid).sum()/valid.sum().clamp_min(1)
    b = (term(delta, torch.zeros_like(delta), reduction="none", beta=.25)*mask).sum()/mask.sum().clamp_min(1)
    mae = ((rows[..., 0]*timing.exp()-rows[..., 5]).abs()*valid).sum()/valid.sum().clamp_min(1)
    pitch = (delta.abs()*mask).sum()/mask.sum().clamp_min(1)*240/np.log(2)
    return 5*a+2*b, mae, pitch


CHECKS = (0, 1, 2, 4, 8, 12, 20, 32, 48)


def fit(data, semantic, neighbors, seed, width):
    from reading_prominence import Prominence, WIDTH
    x, groups, held, rows = data
    if not semantic:
        x = x[:, :WIDTH+1]
    torch.manual_seed(seed)
    net = Prominence(semantic, neighbors, width).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.002, fused=True)
    offsets = torch.arange(int(groups[:, 1].max()), device="cuda")
    start, length = groups.cuda().unbind(1)
    ids = torch.where(offsets < length[:, None], start[:, None]+offsets, -1)
    training, test = ids[~held], ids[held]

    def batch(indices):
        valid = indices >= 0
        z = net(x[indices], valid)
        return objective(rows[indices].masked_fill(~valid[..., None], 0), z)

    checkpoints, scores = [], []
    for epoch in range(CHECKS[-1]+1):
        if epoch:
            net.train()
            for indices in training[torch.randperm(len(training), device="cuda")].split(256):
                loss = batch(indices)[0]
                opt.zero_grad()
                loss.backward()
                opt.step()
        if epoch in CHECKS:
            net.eval()
            with torch.no_grad():
                result = torch.stack(batch(test)).cpu().numpy()
                print(semantic, neighbors, width, seed, epoch, result.round(4), flush=True)
                scores.append(result)
                checkpoints.append({k:v.cpu() for k,v in net.state_dict().items()})
    return checkpoints, np.stack(scores)


def train(data, state, output, seeds):
    for name, semantic, neighbors, width in (("neighbors", True, True, 64),
                                              ("wide", True, True, 128),
                                              ("word", True, False, 64),
                                              ("lexical", False, False, 64)):
        models, scores = zip(*(fit(data, semantic, neighbors, seed, width) for seed in seeds))
        curve = np.mean(scores, 0)
        print(name, "mean", curve.round(4), flush=True)
        for mode, indices in (("duration", [1]), ("pitch", [2]), ("both", [1, 2])):
            best = int(np.argmin((curve[:, indices]/curve[0, indices]).mean(1)))
            if best == 0:
                continue
            config = dict(semantic=semantic, neighbors=neighbors, seeds=seeds, mode=mode,
                          width=width, epoch=CHECKS[best], states=[m[best] for m in models])
            folder = output/(name+"-"+mode)
            folder.mkdir()
            torch.save(dict(state, prominence=config), folder/"attention.pt")


def variants(output, names=None):
    from bank import VOWELS
    state = torch.load(output/"neighbors-duration/attention.pt", map_location="cpu", weights_only=True)
    vowels = [i for p, i in state["vocab"].items() if p[0] in VOWELS]
    for name, options in (("half", dict(scale=.5)), ("vowel", dict(vowels=vowels)),
                          ("vowel-half", dict(vowels=vowels, scale=.5)),
                          ("pace", dict(preserve=True)), ("pace-vowel", dict(preserve=True, vowels=vowels))):
        if names is not None and name not in names:
            continue
        folder = output/name
        folder.mkdir()
        torch.save(dict(state, prominence=dict(state["prominence"], **options)), folder/"attention.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[358, 359, 360, 361])
    args = parser.parse_args()
    args.output.mkdir()
    torch.set_num_threads(1)
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    train(features(*examples(state)), state, args.output, args.seeds)
    variants(args.output)
