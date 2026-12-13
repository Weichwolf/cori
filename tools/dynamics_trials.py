#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare stress-conditioned spectral gains through a frozen waveform decoder."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.voice_colour import (aligned_reader, batch, decode, metrics, sample_set,
                                setup, validation_samples)
from reading_dynamics import Dynamics, stress


def contour(output, target, valid, vowels):
    """Low/mid energy changes across vowel frames at two time scales."""
    def level(z):
        return .5*(2*z[..., :40]).logsumexp(-1)
    error = level(output)-level(target)
    active = valid & (target.amax(-1) > -4.5)
    terms = []
    for lag in (4, 8):
        mask = (active[:, lag:] & active[:, :-lag]
                & (vowels[:, lag:] | vowels[:, :-lag]))
        change = (error[:, lag:]-error[:, :-lag]).abs()
        terms.append((change*mask).sum(1)/mask.sum(1).clamp_min(1))
    return torch.stack(terms).mean(0)


def evaluate(net, data, engine, ids):
    mel, target, valid = batch(*data[:2], ids)
    rows = data[4][ids.cummax(1).values].float()
    updated = net(mel, rows)
    y = decode(updated, *engine, torch.is_grad_enabled())
    motion = contour(y, target, valid, stress(rows)[..., 3] > .5)
    score = torch.cat((metrics(y, target, valid), motion[:, None]), 1)
    penalty = ((updated-mel).square().mean(-1)*(ids >= 0)).sum()/(ids >= 0).sum()
    return score, penalty


@torch.no_grad()
def validate(net, data, engine, samples):
    return torch.cat([evaluate(net, data, engine, ids)[0] for ids in samples]).mean(0)*8.68589


def cost(score, weight):
    mag, env, profile, power, offset, _, broad, motion = score
    return mag+env+.5*profile+.35*power+.15*offset+1.5*broad+weight*motion


def run(state, data, root, seeds, steps):
    engine = setup()
    sampler = sample_set(data[2], max(data[2]))
    held = validation_samples(data)
    samples = [held[i] for i in np.random.default_rng(433).choice(len(held), 10, replace=False)]
    baseline = Dynamics(False).cuda()
    print("base", validate(baseline, data, engine, samples))
    print("full base", validate(baseline, data, engine, held))
    for seed in seeds:
        for name, lexical, weight in (("smooth", False, 0.), ("stress", True, 0.),
                                      ("motion", True, 2.)):
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net = Dynamics(lexical).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=.003, fused=True)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0001)
            folder = root/f"{name}{seed}"
            folder.mkdir()
            best = float("inf")
            start = time.monotonic()
            for step in range(1, steps+1):
                scores, penalty = evaluate(net, data, engine, sampler.sample(384, rng))
                loss = cost(scores.mean(0), weight)+.15*penalty
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step()
                schedule.step()
                if step%50 == 0 or step == steps:
                    score = validate(net, data, engine, samples)
                    print(folder.name, step, score.cpu().numpy().round(3),
                          round(time.monotonic()-start, 1), torch.cuda.max_memory_allocated()//2**20)
                    value = float(cost(score, 1.))
                    if value < best:
                        best = value
                        torch.save(dict(state, dynamics=net.state_dict(), dynamics_lexical=lexical,
                                        dynamics_step=step, dynamics_seed=seed, dynamics_motion=weight),
                                   folder/"attention.pt")
            saved = torch.load(folder/"attention.pt", map_location="cpu", weights_only=True)
            net.load_state_dict(saved["dynamics"])
            print("full", folder.name, saved["dynamics_step"],
                  validate(net, data, engine, held).cpu().numpy().round(4))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=[433, 434])
    cli.add_argument("--steps", type=int, default=150)
    args = cli.parse_args()
    if args.steps < 1:
        cli.error("Expected positive training steps")
    torch.set_num_threads(1)
    state, data = aligned_reader()
    args.output.mkdir()
    run(state, data, args.output, args.seeds, args.steps)
