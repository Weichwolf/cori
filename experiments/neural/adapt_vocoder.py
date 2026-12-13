#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Adapt the last HiFi-GAN stages to spectra predicted by the Cori reader."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.voice_colour import WORK, prepare, batch, sample_set, metrics, setup, decode, validation_samples


def layers(decoder, stages):
    if stages not in (1, 2, 4):
        raise ValueError("Expected one, two or four upsampling stages")
    selected = {}
    for key, pair in decoder.layers.items():
        kind, _, index = key.partition(".")
        if (kind == "conv_post" or stages == 4 or
                (kind == "ups" and int(index) >= 4-stages) or
                (kind == "resblocks" and int(index.split(".")[0]) >= 3*(4-stages))):
            selected[key] = pair
    return selected


def flux(output, target, valid):
    """Compare average spectral movement per band at short and syllabic timescales."""
    active = valid & (target.amax(-1) > -4.5)
    values = []
    for lag in (1, 8):
        mask = active[:, lag:] & active[:, :-lag]
        change = (output[:, lag:]-output[:, :-lag]).abs()-(target[:, lag:]-target[:, :-lag]).abs()
        average = (change*mask[..., None]).sum(1)/mask.sum(1, keepdim=True).clamp_min(1)
        values.append(average.abs().mean(-1))
    return torch.stack(values).mean(0)


def evaluate(output, target, valid):
    return torch.cat([metrics(output, target, valid), flux(output, target, valid)[:, None]], 1)


@torch.no_grad()
def validation(engine, data, samples):
    scores = []
    for ids in samples:
        x, target, valid = batch(*data[:2], ids)
        scores.append(evaluate(decode(x, *engine, False), target, valid))
    return torch.cat(scores).mean(0)*8.68589


def objective(values, detail):
    mag, envelope, profile, power, level, distribution, broad, motion = values.unbind()
    return mag+envelope+.25*profile+.25*power+.25*level+detail*(motion+.5*distribution+.5*broad)


def quick_samples(data):
    torch.manual_seed(343)
    rng = np.random.default_rng(343)
    held = sample_set(data[3])
    return [held.sample(512, rng) for _ in range(8)]


def fit(state, data, folder, seed, stages, detail, steps):
    folder.mkdir()
    engine = setup()
    parts = layers(engine[0], stages)
    params = [v.requires_grad_() for pair in parts.values() for v in pair]
    opt = torch.optim.AdamW(params, lr=.000025, weight_decay=0, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.000002)
    samples = quick_samples(data)
    train = sample_set(data[2])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    print(folder.name, sum(p.numel() for p in params), flush=True)
    torch.cuda.reset_peak_memory_stats()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    best = float("inf")
    for step in range(steps+1):
        if step:
            ids = train.sample(384, rng)
            x, target, valid = batch(*data[:2], ids)
            # Anchor every fourth update on real spectra, with the same boundary extension.
            if step%4 == 0:
                x = batch(data[1], data[1], ids)[0]
            opt.zero_grad(set_to_none=True)
            y = decode(x, *engine, True)
            loss = objective(evaluate(y, target, valid).mean(0), detail)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
        if step in (0, 10, steps) or step%50 == 0:
            score = validation(engine, data, samples)
            end.record()
            end.synchronize()
            print(folder.name, step, score.cpu().numpy().round(3), round(start.elapsed_time(end)/1000, 2),
                  torch.cuda.max_memory_allocated()//2**20, flush=True)
            value = float(objective(score, detail))
            if value < best:
                best = value
                patch = {k:tuple(t.detach().cpu() for t in pair) for k,pair in parts.items()}
                torch.save(dict(state, generator=patch, generator_seed=seed, generator_step=step,
                                generator_detail=detail, generator_stages=stages), folder/"attention.pt")


def assess(data, folders):
    decoder, window, bands = setup()
    samples = validation_samples(data)
    print("validation", sum(len(ids) for ids in samples), flush=True)
    for folder in [None, *folders]:
        name, step, model = "base", 0, decoder
        if folder is not None:
            state = torch.load(folder/"attention.pt", weights_only=True, map_location="cpu")
            name, step = folder.name, state["generator_step"]
            model = decoder.adapted(state["generator"])
        engine = model, window, bands
        score = validation(engine, data, samples)
        print(name, step, score.cpu().numpy().round(4), flush=True)


def replay(data, folders):
    """Check reconstruction separately on held inventory, never in text rendering."""
    decoder, window, bands = setup()
    samples = quick_samples(data)
    for folder in [None, *folders]:
        name, model = "base", decoder
        if folder is not None:
            state = torch.load(folder/"attention.pt", weights_only=True, map_location="cpu")
            name, model = folder.name, decoder.adapted(state["generator"])
        score = validation((model, window, bands), (data[1], data[1]), samples)
        print("replay", name, score.cpu().numpy().round(4), flush=True)


def run(state, data, output, seeds, steps):
    output.mkdir()
    folders = []
    for seed in seeds:
        for name, stages, detail in (("tail", 1, 0.), ("pair", 2, 0.), ("detail", 2, 1.)):
            folders.append(output/f"{name}{seed}")
            fit(state, data, folders[-1], seed, stages, detail, steps)
    assess(data, folders)
    replay(data, folders)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", nargs="+", type=int, default=[343, 344])
    cli.add_argument("--steps", type=int, default=250)
    args = cli.parse_args()
    if args.steps < 1:
        cli.error("Expected positive steps")
    torch.set_num_threads(1)
    state = torch.load(WORK/"context/attention.pt", weights_only=True, map_location="cpu")
    run(state, prepare(WORK, state), args.output, args.seeds, args.steps)
