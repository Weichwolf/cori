#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Train residual flow models and screen their sampling temperatures."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.voice_colour import aligned_reader, sample_set, validation_samples
from inference.models.reading_flow import Flow


def inputs(data, ids):
    valid = ids >= 0
    x, y = (a[ids.clamp_min(0)].float() for a in data[:2])
    return x, y, valid, valid & (y.amax(-1) > -4.5)


def scores(output, target, active):
    def avg(x, mask):
        return (x*mask[..., None]).sum(1)/mask.sum(1, keepdim=True).clamp_min(1)
    motion = []
    for lag in (1, 4, 12):
        mask = active[:, lag:] & active[:, :-lag]
        def delta(z):
            return avg((z[:, lag:]-z[:, :-lag]).abs(), mask)
        motion.append((delta(output)-delta(target)).abs().mean(-1))
    return torch.stack([avg((output-target).abs(), active).mean(-1),
                        torch.stack(motion).mean(0)], -1)


@torch.no_grad()
def validate(net, data, samples, scale):
    values = []
    for ids in samples:
        x, y, valid, active = inputs(data, ids)
        prosody = data[4][ids.clamp_min(0)].float() if net is not None and net.pitched else None
        z = x if net is None else net.sample(x, valid, scale, prosody=prosody)
        values.append(scores(z, y, active))
    return torch.cat(values).mean(0).cpu().numpy().round(5)


def fit(data, state, output, width, seed, steps, pitch=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train = sample_set(data[2], max(data[2]))
    held = validation_samples(data)
    quick = held[::10]
    net = Flow(width, bool(pitch)).cuda()
    print(width, seed, sum(p.numel() for p in net.parameters()), validate(None, data, held, 0))
    opt = torch.optim.AdamW(net.parameters(), lr=.001, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00005)
    start = time.monotonic()
    for step in range(1, steps+1):
        ids = train.sample(3072, rng)
        x, y, valid, active = inputs(data, ids)
        condition = None
        if pitch:
            index = 5 if pitch == "teacher" else 4
            condition = net.conditioning(data[index][ids.clamp_min(0)].float())
        t = torch.rand(len(x), 1, 1, device=x.device)
        source = torch.randn_like(x)
        velocity = y-x-source
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(x, valid, source+t*velocity, t, condition)
        loss = ((pred-velocity).square().mean(-1)*active).sum()/active.sum().clamp_min(1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        schedule.step()
        if step in (50, 250) or step%500 == 0 or step == steps:
            print(width, seed, step, validate(net, data, quick, .5),
                  round(time.monotonic()-start, 1), torch.cuda.max_memory_allocated()//2**20)
    for protected in ([False, True] if pitch else [False]):
        net.protect = protected
        for scale in ([.5] if pitch else [0., .5, 1.]):
            save(data, state, output, width, seed, steps, pitch, net, held, scale)


def save(data, state, output, width, seed, steps, pitch, net, held, scale):
    folder = output/f"flow{width}s{seed}t{int(10*scale)}"
    if pitch:
        prefix = "upper" if net.protect else "full"
        folder = output/f"{prefix}{pitch}{width}s{seed}"
    folder.mkdir()
    torch.save(dict(state, flow=net.state_dict(), flow_width=width, flow_seed=seed,
                    flow_scale=scale, flow_steps=steps, flow_pitch=pitch,
                    flow_protect=net.protect), folder/"attention.pt")
    print("full", folder.name, validate(net, data, held, scale))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--widths", type=int, nargs="+", default=[96, 192])
    cli.add_argument("--seeds", type=int, nargs="+", default=[435, 436])
    cli.add_argument("--steps", type=int, default=1500)
    cli.add_argument("--pitch", nargs="+", choices=["teacher", "predicted"])
    args = cli.parse_args()
    if args.steps < 1 or min(args.widths) < 1:
        cli.error("Expected positive training steps and widths")
    torch.set_num_threads(1)
    state, data = aligned_reader(pitch=bool(args.pitch))
    if not args.pitch:
        data = data[:4]
    args.output.mkdir()
    for seed in args.seeds:
        for width in args.widths:
            for pitch in args.pitch or [None]:
                print("mode", pitch)
                fit(data, state, args.output, width, seed, args.steps, pitch)
