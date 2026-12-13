#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare coupled and independent duration and pitch on primary vowels."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.peak_trials import WORK, fit, indices, features, objective
from training.fit.prominence_trials import summarize
from experiments.neural.predicted_clock import prepare, passages, word_clock
from inference.frontend.clauses import stress_features, word_features
from training.corpus.control_data import check
from training.corpus.splits import VALID
from inference.frontend.lexical_stress import load
from inference.models.reading_nucleus import FRAME, Nucleus, anchors, describe


def collect(work, state, frames, cache):
    units = json.loads((work/"clause-units.json").read_bytes())
    positions = load(work/"hard20/stress.dict")
    parts, details, targets = [], [], []
    cursor = 0
    for name, clauses in sorted(units.items()):
        track = int(name.split("-")[0])
        check(dict(id=name, track=track, role="inventory"))
        with np.load(work/"control-all"/(name+".npz")) as row:
            idx, hz, onset = row["idx"], row["f0"], row["onset"]
            labels = row["labels"].tolist()
        for part in passages(clauses):
            n = sum(len(r[4]) for r in part)
            previous = ""
            mask = []
            for a, b, i, j, words, mark, _ in part:
                parts.append((words, mark, previous, track in VALID))
                ids = onset[i:j].cumsum()-1
                stress = stress_features(words, labels[i:j], onset[i:j], positions)
                lexical = word_features(words, mark, previous)[ids]
                mask.append(anchors(np.column_stack((np.zeros((j-i, 10)), lexical, stress))))
                previous = mark
            a, b = part[0][0], part[-1][1]
            i, j = part[0][2], part[-1][3]
            phones = idx[a:b]-i
            reference = summarize(onset[i:j].cumsum()[phones]-1, np.concatenate(mask)[phones],
                                  np.log(hz[a:b].clip(min=1)/194)*5, hz[a:b] > 0, 10)
            x, controls = frames[cursor], cache[cursor]
            cursor += 1
            starts = x[:, -1] < -1+2/(7*np.exp(x[:, -2]))
            counts = np.diff(np.r_[np.flatnonzero(starts), len(x)])
            extra, _, _ = describe(x[starts], counts, state["vocab"]["#"])
            pred = summarize(word_clock(x), anchors(x), controls[:, 0], controls[:, 1] > .5, FRAME)
            if len(extra) != n or len(pred) != n or len(reference) != n:
                raise ValueError(f"Inconsistent word counts in {name}")
            details.append(extra)
            targets.append(np.column_stack((pred, reference)))
    if cursor != len(frames):
        raise ValueError("Unused predictions")
    return parts, torch.tensor(np.concatenate(details)), torch.tensor(np.concatenate(targets), dtype=torch.float32)


def data(work, state, rows, cache, groups):
    spans = sorted(pair for group in groups for chunk in group.values() for pair in chunk.tolist())
    lengths = [size for _, size in spans]
    if sum(lengths) != len(rows) or len(cache) != len(rows):
        raise ValueError("Incomplete passage cache")
    def split(values):
        return np.split(values.numpy(), np.cumsum(lengths)[:-1])
    return collect(work, state, split(rows), split(cache))


def loss(rows, scores, weights):
    duration_weight, pitch_weight, spread = weights
    keep = (rows[..., 0] > 0) & (rows[..., 5] > 0)
    ratio = (rows[..., 5].clamp_min(1)/rows[..., 0].clamp_min(1)).log()
    delta = scores[..., 0]*.3
    def mean(x):
        return (x*keep).sum()/keep.sum().clamp_min(1)
    timing = mean(F.smooth_l1_loss(delta, ratio, reduction="none", beta=.1))
    adjusted = rows[..., 0]*delta.exp()
    ms = mean((adjusted-rows[..., 5]).abs())
    rounded = (adjusted/FRAME).round().clamp(2, 36)*FRAME
    integer_ms = mean((rounded-rows[..., 5]).abs())
    changed = mean(((rounded-rows[..., 0]).abs() > FRAME/2).float())
    pitch, stats = objective(rows, scores, spread)
    return duration_weight*timing+pitch_weight*pitch, torch.cat((ms[None], stats, integer_ms[None], changed[None]))


MODES = {"clock": (1., 0., 0.), "tone": (0., 1., 1.6), "both": (1., 1., 1.6),
         "plain": (1., 1., 0.), "range": (1., 1., 3.)}


@torch.no_grad()
def ensemble(factory, x, rows, held, states, weights):
    net = factory(128, 2).cuda().eval()
    scores = []
    valid = held >= 0
    for state in states:
        net.load_state_dict(state)
        scores.append(net(x[held], valid))
    pred = torch.stack(scores).mean(0)
    return loss(rows[held].masked_fill(~valid[..., None], 0), pred, weights)[1].cpu()


def train(state, dataset, args):
    parts, details, rows = dataset
    train, held = indices(parts, "cuda")
    torch.set_float32_matmul_precision("high")
    x = torch.cat((features(parts, details.cuda(), True), details[:, 1:].cuda()), -1)
    rows = rows.cuda()
    for ids in (train, held):
        targets = rows[ids[ids >= 0]]
        print("sentences", len(ids), "words", len(targets), "nuclei",
              int(((targets[:, 0] > 0) & (targets[:, 5] > 0)).sum()), flush=True)
    size = len(state["vocab"])+1
    factory = partial(Nucleus, size=size)
    for mode in args.modes:
        weights = MODES[mode]
        print("mode", mode, flush=True)
        models, curves = zip(*(fit(x, rows, train, held, 128, 2, weights, seed, args.epochs,
                                  factory=factory, loss_fn=loss) for seed in args.seeds))
        mean = torch.stack(curves).mean(0)
        best = int((5*mean[:, 5]+mean[:, 1]+.6*mean[:, 2]).argmin())
        epoch = models[0][best][0]
        states = [m[best][1] for m in models]
        stats = ensemble(factory, x, rows, held, states, weights)
        print("chosen", mode, epoch, stats.numpy().round(3), flush=True)
        if epoch:
            settings = dict(width=128, depth=2, size=size, mode=mode, epoch=epoch,
                            states=states, seeds=args.seeds)
            folder = args.output/mode
            folder.mkdir()
            torch.save(dict(state, nucleus=settings), folder/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    cli.add_argument("--seeds", type=int, nargs="+", default=[445, 446, 447, 448])
    cli.add_argument("--epochs", type=int, default=12)
    args = cli.parse_args()
    if args.epochs < 1:
        cli.error("Expected positive epochs")
    torch.set_num_threads(1)
    args.output.mkdir()
    state = torch.load(WORK/"punctS/selected/attention.pt", map_location="cpu", weights_only=True)
    train(state, data(WORK, state, *prepare(WORK, state, predictions_only=True)), args)
