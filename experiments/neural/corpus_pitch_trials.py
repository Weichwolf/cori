#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare pitch adaptation with and without the additional clean inventory."""

import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK, load_network
from training.corpus.splits import VALID
from experiments.neural.phrase_tuning import distribution, dynamics
from experiments.neural.willows_trials import features


def measures(net, data, ids, mel_weight, *, training=False):
    inputs, mels, *_ = data
    mask = ids >= 0
    rows = inputs[ids].float().masked_fill(~mask[..., None], 0)
    x, hz = rows[..., :-1], rows[..., -1]
    voiced = mask & (hz > 0)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=training):
        if mel_weight:
            mel, _, pitch, _, _ = net(x, mask)
        else:
            pitch, _ = net(x, mask, pitch_only=True)
    pitch = pitch.float()
    target = (hz.clamp_min(1)/194).log()*5
    count = voiced.sum().clamp_min(1)
    mae = ((pitch-target).abs()*voiced).sum()/count
    shape = distribution(pitch, target, voiced)/count
    motion = dynamics(pitch, target, voiced)/count
    spectral = pitch.new_zeros(())
    if mel_weight:
        spectral = ((mel-mels[ids].float()).abs().mean(-1)*mask).sum()/mask.sum().clamp_min(1)
    return torch.stack((mae, shape, motion, spectral))


def train(state, old, added, folder, steps, seed, mel_weight):
    net = load_network(state).cuda().eval().requires_grad_(False)
    # Aligned training units lack the later text-predicted word correction.
    del net.prominence
    for source in net.pitch_sources:
        source.phrase.requires_grad_(True)
        source.prosody.requires_grad_(True)
    parameters = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(parameters, lr=.00008, fused=True)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00001)
    weights = torch.tensor([1., .7, .16, mel_weight], device="cuda")
    torch.manual_seed(320)
    validation_rng = np.random.default_rng(320)
    validation = [old[3].sample(4096, validation_rng) for _ in range(24)]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    folder.mkdir()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for step in range(steps+1):
        if step:
            batch = old[2].sample(4096, rng)
            data = old
            if added is not None and step%4 == 0:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.manual_seed(seed+step)
                    batch = added[2].sample(4096, np.random.default_rng(seed+step))
                data = added
            opt.zero_grad(set_to_none=True)
            loss = measures(net, data, batch, mel_weight, training=True) @ weights
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.)
            opt.step()
            decay.step()
        if step in {0, 50, steps} or step%150 == 0:
            with torch.no_grad():
                terms = torch.stack([measures(net, old, ids, 1.) for ids in validation]).mean(0)
            if not torch.isfinite(terms).all():
                raise ValueError("Nonfinite validation")
            pitch = (terms[:3]*(240/math.log(2))).tolist()
            print(folder.name, seed, step, np.round(pitch, 3).tolist(), round(float(terms[3]), 5),
                  round(time.monotonic()-start, 2), torch.cuda.max_memory_allocated()//2**20, flush=True)
    sources = [dict(source, weights={k:v.cpu() for k, v in model.state_dict().items()})
               for source, model in zip(state["pitch_sources"], net.pitch_sources, strict=True)]
    trial = dict(steps=steps, seed=seed, added_inventory_every=4 if added is not None else 0,
                 mel_weight=mel_weight)
    torch.save(dict(state, pitch_sources=sources, corpus_pitch_trial=trial), folder/"neural.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("inventory", type=Path)
    cli.add_argument("--steps", type=int, default=450)
    cli.add_argument("--seeds", type=int, nargs="+", default=[591, 592])
    args = cli.parse_args()
    if args.steps < 1 or len(set(args.seeds)) != len(args.seeds):
        cli.error("Expected positive steps and distinct seeds")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir()
    state = torch.load(WORK/"neural/neural.pt", weights_only=True, map_location="cpu")
    old = features(WORK/"dash-joins", state, VALID)
    added = features(args.inventory, state, None, "secret-agent")
    for label, data, penalty in (("pitch-old", None, 0.), ("pitch-full", added, 0.),
                                ("mel-old", None, .3), ("mel-full", added, .3)):
        for seed in args.seeds:
            train(state, old, data, args.output/f"{label}-{seed}", args.steps, seed, penalty)
