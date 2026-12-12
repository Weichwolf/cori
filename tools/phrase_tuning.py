#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Jointly adapt the two pitch predictors on contiguous clauses of the same sentence."""

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cori import WORK, load_network
from clause_batches import load
from control_net import VALID


def scores(sources, data, ids):
    valid = ids >= 0
    rows = data[ids].float().masked_fill(~valid[..., None], 0)
    x, hz = rows[..., :-1], rows[..., -1]
    target = (hz.clamp_min(1)/194).log()*5
    voiced = hz > 0
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=sources.training):
        pitch = torch.stack([m.analyze(x, valid)[2][0] for m in sources]).mean(0)
    error = (pitch-target).abs()*voiced
    return torch.stack([error.sum(), voiced.sum()])


@torch.no_grad()
def measure(sources, data, validation):
    sources.eval()
    total = torch.zeros(2, device="cuda")
    for width, spans in validation.groups.items():
        clock = torch.arange(width, device="cuda")
        for chunk in spans.split(max(1, 8192//int(width))):
            start, length = chunk.unbind(1)
            ids = torch.where(clock < length[:, None], start[:, None]+clock, -1)
            total += scores(sources, data, ids)
    return float(total[0]/total[1])*(240/math.log(2))


def train(state, data, output, steps, seed, scope):
    vocab, inputs, _, training, validation = data
    if state["vocab"] != vocab or state.get("stress"):
        raise ValueError("Expected Context features")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sources = load_network(state).pitch_sources.cuda()
    if scope == "phrase":
        sources.requires_grad_(False)
        for model in sources:
            model.phrase.requires_grad_(True)
            model.prosody.requires_grad_(True)
    params = [p for p in sources.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=.00008, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00001)
    output.mkdir()
    best = float("inf")
    torch.cuda.reset_peak_memory_stats()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    for step in range(steps+1):
        if step:
            sources.train()
            opt.zero_grad(set_to_none=True)
            cost, count = scores(sources, inputs, training.sample(4096, rng))
            (cost/count.clamp_min(1)).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            schedule.step()
        if step in (0, 50, steps) or step%200 == 0:
            score = measure(sources, inputs, validation)
            end.record()
            end.synchronize()
            print(scope, seed, step, round(score, 3), round(start.elapsed_time(end)/1000, 2),
                  torch.cuda.max_memory_allocated()//2**20, flush=True)
            if score < best:
                best = score
                updated = [dict(previous, weights=model.state_dict())
                           for previous, model in zip(state["pitch_sources"], sources, strict=True)]
                torch.save(dict(state, pitch_sources=updated, tune_step=step, tune_seed=seed,
                                tune_scope=scope), output/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=[333, 334])
    cli.add_argument("--steps", type=int, default=800)
    args = cli.parse_args()
    if args.steps < 1:
        cli.error("Expected positive steps")
    torch.set_num_threads(1)
    state = torch.load(WORK/"context/attention.pt", weights_only=True, map_location="cpu")
    data = load(WORK/"control-all", WORK/"clause-units.json", "cuda", VALID, WORK/"mel22",
                sentences=True, join_validation=True)
    args.output.mkdir()
    for name, mix in (("partial", .5), ("reset", 1.)):
        folder = args.output/name
        folder.mkdir()
        torch.save(dict(state, clause_mix=mix), folder/"attention.pt")
    for seed in args.seeds:
        for scope in ("phrase", "full"):
            train(state, data, args.output/f"{scope}{seed}", args.steps, seed, scope)
