#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Adapt only the mel decoder to a fixed text-derived pitch contour."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.corpus.clause_batches import load
from training.corpus.splits import VALID
from inference.models.reading_melody import attach
from inference.models.reading_net import Reading
from training.fit.reading_net import loss


def train(state, data, output, steps, seed):
    vocab, inputs, targets, train_set, val_set = data
    if state["vocab"] != vocab or state.get("stress"):
        raise ValueError("Incompatible text features")
    net = Reading(len(vocab)+1, state["width"], state["attention"], state["pitch_bins"],
                  phrase=state.get("phrase", False))
    net.load_state_dict(state["net"])
    if "pitch_sources" in state:
        attach(net, state)
    net.cuda().eval().requires_grad_(False)
    decoder = (net.condition, net.back, net.mel)
    for module in decoder:
        module.requires_grad_(True)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=.00015, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00002)
    torch.manual_seed(320)
    rng = np.random.default_rng(320)
    validation = [val_set.sample(4096, rng) for _ in range(12)]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.cuda.reset_peak_memory_stats()
    best = float("inf")
    output.mkdir()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for step in range(steps+1):
        if step:
            # The front and all pitch sources stay in evaluation mode.
            for module in decoder:
                module.train()
            opt.zero_grad(set_to_none=True)
            costs = loss(net, inputs, targets, train_set.sample(4096, rng))
            (costs[0]+.35*costs[1]).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            schedule.step()
        if step in (0, 50, steps) or step%250 == 0:
            net.eval()
            with torch.no_grad():
                score = torch.stack([loss(net, inputs, targets, ids) for ids in validation]).mean(0)
            value = float(score[0]+.35*score[1])
            if not np.isfinite(value):
                raise ValueError("Invalid loss")
            end.record()
            end.synchronize()
            print(output.name, seed, step, score[:2].cpu().numpy().round(5),
                  round(start.elapsed_time(end)/1000, 2), round(torch.cuda.max_memory_allocated()/2**20),
                  flush=True)
            if value < best:
                best = value
                weights = net.state_dict()
                model = dict(state, net={k:weights[k] for k in state["net"]},
                             adapt_seed=seed, adapt_step=step, adapt_validation=score.tolist())
                torch.save(model, output/"attention.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=324)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Expected positive training steps")
    w = args.work
    data = load(w/"control-all", w/"clause-units.json", "cuda", VALID, w/"mel22")
    for directory in args.models:
        state = torch.load(directory/"attention.pt", map_location="cpu", weights_only=True)
        train(state, data, w/f"adapt-{directory.name}-{args.seed}", args.steps, args.seed)
