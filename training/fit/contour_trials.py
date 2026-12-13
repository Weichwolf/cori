#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit gains for different rates of pitch movement on text-predicted clocks."""

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK
from training.corpus.clause_batches import Batches
from inference.models.reading_melody import bands
from experiments.neural.predicted_clock import prepare


def controls(work, state):
    rows, predictions, train, held = prepare(work, state)
    return rows[:, -1].clone(), predictions[:, :2].contiguous(), train, held


def features(data, ids):
    hz, estimates = data[:2]
    valid = ids >= 0
    pitch, prob = estimates[ids].unbind(-1)
    target = hz[ids].float()
    mask = valid & (target > 0)
    return pitch, bands(pitch, prob*valid), (target.clamp_min(1)/194).log()*5, mask


def errors(batch, params):
    pitch, movements, target, mask = batch
    estimate = pitch[..., None]+movements @ params.T
    weight = mask.float()[..., None]
    count = weight.sum(1, keepdim=True).clamp_min(1)

    def spread(x):
        mean = (x*weight).sum(1, keepdim=True)/count
        return ((((x-mean).square()*weight).sum(1)/count[:, 0])+1e-6).sqrt()

    y = target[..., None]
    sd, ref = spread(estimate), spread(y)
    n = weight.sum(1)
    return torch.stack([((estimate-y).abs()*weight).sum((0, 1)),
                        ((sd-ref).abs()*n).sum(0), (sd*n).sum(0),
                        (ref*n).sum(0).expand_as(params[:, 0]),
                        n.sum().expand_as(params[:, 0])])


@torch.no_grad()
def validate(data, params):
    total = params.new_zeros(5, len(params))
    for width, spans in data[3].items():
        clock = torch.arange(width, device=params.device)
        for chunk in spans.split(max(1, 16384//width)):
            start, length = chunk.unbind(1)
            ids = torch.where(clock < length[:, None], start[:, None]+clock, -1)
            total += errors(features(data, ids), params)
    return (total[:-1]/total[-1]*(240/math.log(2))).T.cpu().numpy()


def train(data, output, state, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    training = Batches({k: v.tolist() for k,v in data[2].items()}, "cuda")
    names = ["point", "balance", "span", "wide"]
    penalty = torch.tensor([0., .5, 1., 2.], device="cuda")
    params = torch.zeros(len(names), 4, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([params], lr=.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1200, eta_min=.0005)
    for step in range(1201):
        if step:
            batch = features(data, training.sample(16384, rng))
            mae, spread, _, _, count = errors(batch, params)
            loss = (mae+penalty*spread)/count.clamp_min(1)
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
            schedule.step()
            with torch.no_grad():
                params.clamp_(-.5, .8)
        if step in (0, 100, 400, 800, 1200):
            scores = validate(data, params)
            for name, gain, metrics in zip(names, params, scores, strict=True):
                print(name, seed, step, gain.detach().cpu().numpy().round(3),
                      metrics.round(2), flush=True)
    for name, gain in zip(names, params.detach().cpu(), strict=True):
        folder = output/f"{name}{seed}"
        folder.mkdir()
        torch.save(dict(state, band_gain=gain.clone()), folder/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=[348, 349])
    args = cli.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    data = controls(WORK, state)
    for seed in args.seeds:
        train(data, args.output, state, seed)
