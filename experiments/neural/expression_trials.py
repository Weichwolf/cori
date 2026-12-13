#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare sentence pitch curves and individual word accents on expressive speech."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.expression_targets import WORK
from inference.models.reading_expression import Expression

STEPS = (0, 5, 15, 40, 100)
SEEDS = (511, 512, 513, 514)


def spread(x, valid):
    n = valid.sum((1, 2)).clamp_min(1)
    mean = (x*valid).sum((1, 2))/n
    return ((((x-mean[:, None, None])**2)*valid).sum((1, 2))/n+1e-5).sqrt()


def errors(batch, delta, smooth):
    pred, real, valid = batch[..., -6:].split(2, -1)
    out = pred+delta
    transform = (lambda z: F.smooth_l1_loss(z, torch.zeros_like(z), beta=.5, reduction="none")) if smooth else torch.abs
    pitch = (transform(out-real)*valid).sum()/valid.sum().clamp_min(1)
    scale = transform(spread(out, valid)-spread(real, valid)).mean()
    return pitch, scale


def fit(batch, held, seed, width, local, weight, steps):
    torch.manual_seed(seed)
    net = Expression(width, local).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.012)
    history = []
    for step in range(steps+1):
        if held is not None and step in STEPS:
            with torch.no_grad():
                history.append(torch.stack(errors(held, net(held[..., :-6]), False)))
        if step == steps:
            break
        pitch, scale = errors(batch, net(batch[..., :-6]), True)
        opt.zero_grad(set_to_none=True)
        (pitch+weight*scale).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
    return net.cpu().state_dict(), history


def run(args):
    rows = torch.load(args.data, weights_only=True)
    data = nn.utils.rnn.pad_sequence([x for h, x in rows], batch_first=True).cuda()
    mask = torch.tensor([h for h, x in rows], device="cuda")
    train, held = data[~mask], data[mask]
    state = torch.load(WORK/"cadence-joint/ending/attention.pt", weights_only=True, map_location="cpu")
    args.output.mkdir()
    for label, width, local in (("curve", 24, False), ("word", 24, True), ("wide", 80, True)):
        for weight in (0., .8):
            name = label+("Spread" if weight else "")
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            samples = [fit(train, held, s, width, local, weight, 100)[1] for s in SEEDS]
            metrics = torch.stack([torch.stack(v) for v in samples]).mean(0).cpu().numpy()*100
            best = STEPS[np.argmin(metrics[:, 0]+.5*metrics[:, 1])]
            print(name, "best", best, "seconds", round(time.perf_counter()-start, 2),
                  "MiB", round(torch.cuda.max_memory_allocated()/2**20), metrics.round(2).tolist(), flush=True)
            if best:
                states = [fit(data, None, s, width, local, weight, best)[0] for s in SEEDS]
                config = dict(states=states, width=width, local=local, steps=best, seeds=SEEDS)
                path = args.output/name
                path.mkdir()
                torch.save(dict(state, expression=config), path/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    torch.set_num_threads(1)
    run(cli.parse_args())
