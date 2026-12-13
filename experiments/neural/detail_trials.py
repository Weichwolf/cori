#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare temporal regression, motion statistics and a learned spectral critic."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.voice_colour import WORK, prepare, sample_set, validation_samples
from inference.models.reading_detail import Critic, Detail


def masked(z, mask):
    return (z*mask).sum()/mask.sum().clamp_min(1)


def costs(mel, target, active):
    error = mel-target
    absolute = masked(error.abs().mean(-1), active)
    delta = masked(error.diff(dim=1).abs().mean(-1), active[:, 1:] & active[:, :-1])
    motion = []
    for lag in (1, 4, 12):
        keep = active[:, lag:] & active[:, :-lag]
        change = (mel[:, lag:]-mel[:, :-lag]).abs()-(target[:, lag:]-target[:, :-lag]).abs()
        mean = (change*keep[..., None]).sum(1)/keep.sum(1, keepdim=True).clamp_min(1)
        motion.append(mean.abs().mean())
    return torch.stack([absolute, delta, torch.stack(motion).mean()])


def batch(data, ids):
    valid = ids >= 0
    x, y = [v[ids].float() for v in data[:2]]
    return x, y, valid, valid & (y.amax(-1) > -4.5)


@torch.no_grad()
def validate(net, data, samples):
    values = []
    for ids in samples:
        x, y, valid, active = batch(data, ids)
        values.append(costs(net(x, valid), y, active))
    return torch.stack(values).mean(0)


def fit(state, data, folder, seed, width, steps, mode):
    torch.manual_seed(345)
    rng = np.random.default_rng(345)
    held = sample_set(data[3], budget=2048)
    samples = [held.sample(4096, rng) for _ in range(12)]
    train = sample_set(data[2], budget=2048)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Detail(width).cuda()
    critic = Critic().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.0006, fused=True)
    disc = torch.optim.AdamW(critic.parameters(), lr=.0002, betas=(.5,.9), fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00005)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    folder.mkdir()
    print(folder.name, sum(p.numel() for p in net.parameters()), flush=True)
    torch.cuda.reset_peak_memory_stats()
    start.record()
    best = float("inf")
    for step in range(steps+1):
        if step:
            x, target, valid, active = batch(data, train.sample(3072, rng))
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mel = net(x, valid)
            absolute, delta, motion = costs(mel, target, active)
            loss = absolute+.25*delta
            if mode != "plain":
                loss = loss+.65*motion
            if mode in ("critic", "light"):
                critic.requires_grad_(True)
                disc.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    real, fake = critic(torch.cat([target, mel.detach()]), valid.repeat(2, 1)).chunk(2)
                masked((real-1).square()+fake.square(), active).backward()
                disc.step()
                critic.requires_grad_(False)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    fake = critic(mel, valid)
                weight = .12 if mode == "critic" else .02
                loss = loss+weight*masked((fake-1).square(), active)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
        if step in (0, 50, steps) or step%250 == 0:
            values = validate(net, data, samples)
            end.record()
            end.synchronize()
            print(folder.name, step, values.cpu().numpy().round(5), round(start.elapsed_time(end)/1000, 2),
                  torch.cuda.max_memory_allocated()//2**20, flush=True)
            score = float(values[0]+.25*values[1]+(.65 if mode != "plain" else 0.)*values[2])
            if score < best:
                best = score
                torch.save(dict(state, detail=net.state_dict(), detail_width=width, detail_seed=seed,
                                detail_mode=mode, detail_step=step), folder/"attention.pt")


@torch.no_grad()
def assess(data, folders):
    samples = validation_samples(data)
    for folder in [None, *folders]:
        if folder is None:
            net, step, name = Detail(1), 0, "base"
        else:
            state = torch.load(folder/"attention.pt", map_location="cpu", weights_only=True)
            net = Detail(state["detail_width"])
            net.load_state_dict(state["detail"])
            step, name = state["detail_step"], folder.name
        net.cuda().eval()
        all_scores = []
        for ids in samples:
            x, target, valid, active = batch(data, ids)
            mel = net(x, valid)
            for i in range(len(x)):
                sl = slice(i, i+1)
                all_scores.append(costs(mel[sl], target[sl], active[sl]))
        print(name, step, len(all_scores), torch.stack(all_scores).mean(0).cpu().numpy().round(5),
              flush=True)


def run(state, data, output, seeds, steps, width, modes):
    output.mkdir()
    folders = []
    for seed in seeds:
        for mode in modes:
            folders.append(output/f"{mode}{seed}")
            fit(state, data, folders[-1], seed, width, steps, mode)
    assess(data, folders)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", nargs="+", type=int, default=[345, 346])
    cli.add_argument("--width", type=int, default=128)
    cli.add_argument("--steps", type=int, default=1500)
    modes = ("plain", "motion", "critic", "light")
    cli.add_argument("--modes", choices=modes, nargs="+", default=modes)
    args = cli.parse_args()
    if min(args.steps, args.width) <= 0:
        cli.error("Expected positive width and step count")
    torch.set_num_threads(1)
    state = torch.load(WORK/"context/attention.pt", map_location="cpu", weights_only=True)
    run(state, prepare(WORK, state), args.output, args.seeds, args.steps, args.width, args.modes)
