#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare frame, phrase and spectral envelope prediction on complete clauses."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.voice_colour import aligned_reader, sample_set, validation_samples, setup, decode
from inference.models.reading_levels import Levels, level, smooth


def errors(output, target, valid):
    active = valid & (target.amax(-1) > -4.5)
    def mean(x):
        return (x*active).sum(1)/active.sum(1).clamp_min(1)
    diff = level(output)-level(target)
    offset = mean(diff.squeeze(-1))
    diff = diff-offset[:, None, None]
    mag = output-target
    mag = mag-mean(mag.mean(-1))[:, None, None]
    def contour(width):
        return mean(smooth(diff, active, width).squeeze(-1).abs())
    return torch.stack([mean(mag.abs().mean(-1)), mean(diff.squeeze(-1).abs()),
                        contour(9), contour(41), offset.abs()], 1)


def evaluate(net, data, ids, engine):
    valid = ids >= 0
    index = ids.cummax(1).values
    mel, target, rows = (data[i][index].float() for i in (0, 1, 4))
    updated = net(mel, rows, valid)
    mask = valid
    if engine is not None:
        lengths = valid.sum(1)
        clock = torch.arange(ids.size(1), device=ids.device)
        mask = (clock >= 3) & (clock < lengths[:, None]-3)
        last = updated[torch.arange(len(ids), device=ids.device), lengths-1]
        padded = torch.where(valid[..., None], updated, last[:, None])
        output = decode(padded, *engine, torch.is_grad_enabled())
    else:
        output = updated
    penalty = ((updated-mel).square().mean(-1)*valid).sum()/valid.sum()
    return errors(output, target, mask), penalty


def cost(stats):
    mag, frame, short, long, shift = stats
    return mag+.5*frame+short+long+.25*shift


@torch.no_grad()
def validate(net, data, samples, engine):
    return torch.cat([evaluate(net, data, ids, engine)[0] for ids in samples]).mean(0)*8.68589


MODES = {"frame": (64, 1, False), "phrase": (64, 1, True),
         "bands": (64, 8, True), "wide": (128, 16, True)}


def fit(state, data, root, mode, seed, steps, engine, held, quick, parent=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sampler = sample_set(data[2], max(data[2]))
    width, knots, context = MODES[mode]
    params = dict(width=width, knots=knots, context=context)
    net = Levels(**params).cuda()
    name = f"{mode}{seed}"
    if parent is not None:
        source = torch.load(parent/name/"attention.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(source["levels"])
    opt = torch.optim.AdamW(net.parameters(), lr=.0003 if engine else .002, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00003)
    folder = root/name
    folder.mkdir()
    best = float("inf")
    print("fit", name, sum(p.numel() for p in net.parameters()))
    start = time.monotonic()
    for step in range(1, steps+1):
        ids = sampler.sample(384 if engine else 4096, rng)
        stats, penalty = evaluate(net, data, ids, engine)
        loss = cost(stats.mean(0))+.15*penalty
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        schedule.step()
        if step in (1, 50) or step%max(1, steps//4) == 0 or step == steps:
            score = validate(net, data, quick, engine)
            print(name, step, score.cpu().numpy().round(4), round(time.monotonic()-start, 2),
                  torch.cuda.max_memory_allocated()//2**20, flush=True)
            value = float(cost(score))
            if value < best:
                best = value
                torch.save(dict(state, levels=net.state_dict(), level_params=params,
                                level_step=step, level_seed=seed, level_wave=engine is not None),
                           folder/"attention.pt")
    saved = torch.load(folder/"attention.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(saved["levels"])
    print("full", name, saved["level_step"], validate(net, data, held, engine).cpu().numpy().round(4),
          flush=True)


def run(state, data, args):
    engine = setup() if args.wave else None
    held = validation_samples(data)
    quick = [held[i] for i in np.random.default_rng(449).choice(len(held), 10, replace=False)]
    base = Levels(64, 1, False).cuda()
    print("full parent", validate(base, data, held, engine).cpu().numpy().round(4), flush=True)
    for seed in args.seeds:
        for mode in args.modes:
            fit(state, data, args.output, mode, seed, args.steps, engine, held, quick, args.parent)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    cli.add_argument("--seeds", type=int, nargs="+", default=[449, 450])
    cli.add_argument("--steps", type=int, default=1000)
    cli.add_argument("--wave", action="store_true")
    cli.add_argument("--parent", type=Path)
    args = cli.parse_args()
    if args.steps < 1:
        cli.error("Expected positive steps")
    torch.set_num_threads(1)
    args.output.mkdir()
    run(*aligned_reader(), args)
