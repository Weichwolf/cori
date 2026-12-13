#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare shared and factorized sentence mixtures on the current reader clock."""

import argparse
from functools import partial
import os
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.mixture_trials import likelihood, indices, fit, features, condition, range_loss
from experiments.neural.rhythm_data import WORK, training, STEP, RATE
from experiments.neural.response_data import inner
from inference.models.reading_rhythm import Rhythm, expected

HOP = 1000*STEP/RATE
MODES = {"one": (1, False, 0.), "split": (6, True, 0.), "joint": (6, False, 0.),
         "motion": (6, False, .5)}


def density(rows, outputs, separate):
    mu, sigma, time, pitch = outputs
    keep = (rows[..., 3:5] >= 2) & (rows[..., 8:10] >= 2)
    timed = (rows[..., :1] > 0) & (rows[..., 5:6] > 0)
    ratio = (rows[..., 5:6].clamp_min(1)/rows[..., :1].clamp_min(1)).log()
    delta = 2*(rows[..., 6:8]-rows[..., 1:3])
    if separate:
        a = likelihood(ratio*5, timed, mu[..., :1], sigma[..., :1], time)
        b = likelihood(delta, keep, mu[..., 1:], sigma[..., 1:], pitch)
        return (a*timed.sum()+b*keep.sum())/(timed.sum()+keep.sum()).clamp_min(1)
    return likelihood(torch.cat([ratio*5, delta], -1), torch.cat([timed, keep], -1),
                      mu, sigma, time)


def timing(rows, scores):
    base, target = rows[..., 0], rows[..., 5]
    valid = (base > 0) & (target > 0)
    frames = (base/HOP).round()*(.2*scores[..., 0]).exp()
    rounded = torch.maximum(frames.round(), 2*rows[..., 10])
    pred = (frames+(rounded-frames).detach())*HOP
    err = pred-target
    ratio = (pred.clamp_min(1)/target.clamp_min(1)).log()
    motion = ratio[:, 1:]-ratio[:, :-1]
    pairs = valid[:, 1:] & valid[:, :-1]

    def avg(x, keep):
        return (x*keep).sum()/keep.sum().clamp_min(1)

    local = avg(F.smooth_l1_loss(err/40, torch.zeros_like(err), reduction="none"), valid)
    penalty = local+avg(motion.abs(), pairs)
    return penalty, [avg(err.abs(), valid), avg(motion.abs(), pairs)*1000,
                     avg((rounded != (base/HOP).round()).float(), valid)*100]


def objective(rows, outputs, weight, *, separate):
    scores = expected(outputs)
    nll = density(rows, outputs, separate)
    pitch, metrics = range_loss(rows, scores, 1.6)
    local, clock = timing(rows, scores)
    return nll+pitch+weight*local, torch.stack([nll*1000, *clock, metrics[0], metrics[1], metrics[2]]).detach()


def normalize(rows, tracks, held):
    """Remove training chapter speed ratios without touching validation targets."""
    result = rows.clone()
    for track in tracks.unique():
        mask = (tracks == track) & ~held
        if mask.any():
            result[mask, 5] *= rows[mask, 0].sum()/rows[mask, 5].sum().clamp_min(1)
    return result


def data(folder, chapters=False):
    parts, chunks, tracks = [], [], []
    for path in [folder/"data-0.pt", folder/"data-1.pt", folder/"singles.pt"]:
        for name, group, rows in torch.load(path, weights_only=True, map_location="cpu"):
            training(name)
            if sum(len(words) for words, _ in group) != len(rows):
                raise ValueError("Inconsistent passage clock")
            track = int(name.split("-")[0])
            tracks.extend([track]*len(rows))
            previous = ""
            for words, mark in group:
                parts.append((words, mark, previous, track % 5 == 2 if chapters else inner(name)))
                previous = mark
            chunks.append(rows)
    train, held = indices(parts, "cuda")
    rows = torch.cat(chunks).cuda()
    print("train inner words", len(train), len(held), len(rows))
    x = condition(features(parts, rows[:, :5], False), rows[:, :5])
    mask = torch.zeros(len(rows), dtype=torch.bool)
    mask[held[held >= 0].cpu()] = True
    normalized = normalize(rows.cpu(), torch.tensor(tracks), mask).cuda() if chapters else None
    return x, rows, train, held, normalized


def run(args):
    args.root.mkdir()
    x, rows, train, held, normalized = data(args.data, args.chapters)
    parent = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    torch.set_float32_matmul_precision("high")
    trials = [(m, rows) for m in args.modes]
    if args.chapters:
        trials.extend(("center-"+m, normalized) for m in args.modes)
    for mode, targets in trials:
        k, separate, weight = MODES[mode.removeprefix("center-")]
        print("mode", mode, flush=True)
        factory = partial(Rhythm, components=k, separate=separate)
        fits, curves = zip(*(fit(x, targets, train, held, args.width, 2, weight, seed, args.epochs,
                                 factory=factory, loss_fn=partial(objective, separate=separate))
                             for seed in args.seeds))
        curve = torch.stack(curves).mean(0)
        best = int(curve[:, 0].argmin())
        states = [f[best][1] for f in fits]
        print("chosen", mode, fits[0][best][0], curve[best].tolist(), sum(v.numel() for v in states[0].values()))
        config = dict(width=args.width, depth=2, components=k, separate=separate, rhythm=True,
                      conditioned=True, mode="both", semantic=True, states=states,
                      seeds=args.seeds, epoch=fits[0][best][0])
        with torch.inference_mode():
            net = factory(args.width, 2, playback=True).cuda().eval()
            pred = []
            for state in states:
                net.load_state_dict(state)
                pred.append(net(x[held], held >= 0))
            scores = torch.stack(pred).mean(0)
            labels = rows[held].masked_fill((held < 0)[..., None], 0)
            for scale in (0., 1., 2.):
                y = scores.clone()
                y[..., 0] = (y[..., 0]*scale).clamp(-1.5, 1.5)
                print("rounded", mode, scale, torch.stack(timing(labels, y)[1]).tolist(), flush=True)
        folder = args.root/mode
        folder.mkdir()
        torch.save(dict(parent, prominence=config), folder/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=[651, 652, 653, 654])
    cli.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    cli.add_argument("--epochs", type=int, default=12)
    cli.add_argument("--width", type=int, default=128)
    cli.add_argument("--chapters", action="store_true", help="Compare raw and chapter-normalized training targets")
    args = cli.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(1)
    run(args)
