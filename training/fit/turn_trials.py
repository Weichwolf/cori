#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare paragraph, dialogue and semantic sentence pause models."""

import argparse
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.turn_data import WORK, training_data
from experiments.neural.response_data import inner
from inference.models.reading_turns import inputs, network, seams

SEEDS = (621, 622, 623, 624)
STEPS = (10, 25, 50, 100, 200, 400, 800)


def fit(x, y, train, held, width, seed, steps):
    torch.manual_seed(seed)
    net = network(x.size(1), width).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.004 if x.size(1) < 100 else .001, fused=True)
    errors = []
    for step in range(1, steps+1):
        net.train()
        ids = train[torch.randint(len(train), (256,), device="cuda")]
        loss = F.smooth_l1_loss(net(x[ids]).flatten(), y[ids], beta=.10)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if step in STEPS and held is not None:
            net.eval()
            with torch.no_grad():
                errors.append((net(x[held]).flatten().clamp(.12, 2.2)-y[held]).abs().mean())
    if held is not None:
        return torch.stack(errors)*1000
    return net.cpu().state_dict()


def variants(root):
    state = torch.load(root/"context/attention.pt", weights_only=True, map_location="cpu")
    (root/"blend").mkdir()
    torch.save(dict(state, turns=dict(state["turns"], weight=.5)), root/"blend"/"attention.pt")
    state["turns"]["selective"] = True
    (root/"selective").mkdir()
    torch.save(state, root/"selective/attention.pt")


def run(root, data):
    rows, times, flags = [], [], []
    for name, text, gaps in data:
        for row in seams(text):
            rows.append(row)
            times.append(gaps[row[0]]/1000)
            flags.append(inner(name))
    y = torch.tensor(times, device="cuda")
    ids = torch.arange(len(y), device="cuda")
    mask = torch.tensor(flags, device="cuda")
    train, held = ids[~mask], ids[mask]
    print(len(data), "passages", len(train), "fit", len(held), "selection")
    parent = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    for mode in ("layout", "context", "semantic"):
        width = 32
        x = inputs(rows, mode, "cuda")
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        curve = torch.stack([fit(x, y, train, held, width, seed, STEPS[-1]) for seed in SEEDS])
        steps = STEPS[int(curve.mean(0).argmin())]
        states = [fit(x, y, ids, None, width, seed, steps) for seed in SEEDS]
        print(mode, curve.mean(0).cpu().numpy().round(2), steps, round(time.monotonic()-start, 2),
              torch.cuda.max_memory_allocated()//2**20, flush=True)
        cfg = dict(mode=mode, states=states, width=width, seeds=list(SEEDS), steps=steps)
        (root/mode).mkdir()
        torch.save(dict(parent, turns=cfg), root/mode/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    run(args.root, training_data(args.root/"train.json"))
    variants(args.root)
