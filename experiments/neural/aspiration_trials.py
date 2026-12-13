#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Train an unpitched decoder to match the smoothed spectrum of inventory vowels."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.phonation_trials import dataset
from experiments.neural.voice_colour import analyse, slaney, SIZE
from inference.models.reading_phonation import Aspiration


def cost(net, data, ids, generator, window, bands):
    pred, pitch, mel, mask, weak = data
    x = pred[ids].float().masked_fill((ids < 0)[...,None], -11.)
    z = torch.randn(*ids.shape, net.width, device="cuda", generator=generator)
    out = analyse(net(x, z), window, bands)
    y = mel[ids].float()
    # Learn the broad vowel envelope. Attenuate the lowest harmonic region.
    target = F.avg_pool1d(y, 7, 1, 3, count_include_pad=False)
    target = target-(1-torch.arange(80, device="cuda")/22).clamp_min(0)*2
    valid = mask[ids] & (ids >= 0)
    weight = valid[...,None]/valid.sum().clamp_min(1)
    error = out-target
    frame = (error.abs()*weight).sum((0,1)).mean()
    profile = (error*weight).sum((0,1)).abs().mean()
    return torch.stack([frame, profile])


def fit(data, train, held, width, seed, steps):
    torch.manual_seed(seed)
    model = Aspiration(width).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0002)
    window = torch.hann_window(SIZE, device="cuda")
    bands = slaney().cuda()
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    start = time.monotonic()
    for step in range(1, steps+1):
        ids = train.sample(2048, rng)
        values = cost(model, data, ids, gen, window, bands)
        opt.zero_grad(set_to_none=True)
        (values[0]+.5*values[1]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        schedule.step()
        if step in (1, 100, 300, steps):
            with torch.no_grad():
                g = torch.Generator(device="cuda").manual_seed(485)
                val = [cost(model, data, batch, g, window, bands) for batch in held]
                print(width, seed, step, torch.stack(val).mean(0).cpu().numpy().round(3))
    print("seconds, MiB", round(time.monotonic()-start, 2), round(torch.cuda.max_memory_allocated()/2**20))
    return model.cpu().state_dict()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--steps", type=int, default=1000)
    args = cli.parse_args()
    torch.set_num_threads(1)
    data, train, valid = dataset(args.source, args.cache, held_batches=True)
    args.output.mkdir()
    rng = np.random.default_rng(485)
    torch.manual_seed(485)
    held = [valid.sample(2048, rng) for _ in range(24)]
    for width in (64, 192):
        for seed in (485,486):
            state = fit(data, train, held, width, seed, args.steps)
            torch.save(dict(width=width, aspiration=state), args.output/f"air{width}_{seed}.pt")
