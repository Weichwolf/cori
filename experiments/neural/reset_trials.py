#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit joint sentence onset corrections to measured errors of the frozen reader."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.turn_data import WORK, VALID, check
from experiments.neural.response_data import inner
from inference.models.reading_resets import network, SCALE

STEPS = (0, 10, 25, 50, 100, 200, 400)
SEEDS = (631, 632, 633, 634)
MODES = {"text": (20, 32), "clock": (21, 32), "feedback": (30, 32), "wide": (30, 128)}


def tensors(rows):
    tracks = []
    for row in rows:
        track = int(row["name"].split("-")[0])
        check(dict(id=row["name"], track=track, role="inventory"))
        if track in VALID:
            raise ValueError("Development rows in training set")
        tracks.append(track)
    x = torch.tensor([r["x"] for r in rows], dtype=torch.float32, device="cuda")
    y = torch.tensor([r["delta"] for r in rows], dtype=torch.float32, device="cuda")
    valid = torch.tensor([r["mask"] for r in rows], device="cuda")
    books = torch.tensor(tracks, device="cuda")//100
    held = torch.tensor([inner(r["name"]) for r in rows], device="cuda")
    return x, y/x.new_tensor(SCALE), valid, books, held


def metrics(pred, y, mask):
    return ((pred-y).abs()*mask).sum(0)/mask.sum(0).clamp_min(1)*y.new_tensor(SCALE)


def fit(x, y, mask, train, test, width, steps, sweep):
    """Train four independently seeded heads with identical minibatch budgets."""
    models = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        models.append(network(x.size(1), width).cuda())
    heads = torch.nn.ModuleList(models)
    opt = torch.optim.AdamW(heads.parameters(), lr=.005, fused=True)
    scores = []
    for step in range(steps+1):
        if step:
            heads.train()
            ids = train[torch.randint(len(train), (256,), device=x.device)]
            pred = torch.stack([m(x[ids]).tanh() for m in heads])
            loss = F.smooth_l1_loss(pred, y[ids].expand_as(pred), reduction="none", beta=.4)
            loss = (loss*mask[ids]).sum(1)/mask[ids].sum(0).clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            torch.nn.utils.clip_grad_norm_(heads.parameters(), 2.)
            opt.step()
        if sweep and step in STEPS:
            heads.eval()
            with torch.no_grad():
                pred = torch.stack([m(x[test]).tanh() for m in heads]).mean(0)
                scores.append(metrics(pred, y[test], mask[test]))
    if sweep:
        return torch.stack(scores).cpu()
    return heads.eval()


def run(root, modes):
    rows = json.loads((root/"targets.json").read_bytes())
    data, y, mask, books, held = tensors(rows)
    ids = torch.arange(len(rows), device="cuda")
    print("fit / inner", int((~held).sum()), int(held.sum()), "valid", mask.sum(0).tolist())
    parent = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    for mode in modes:
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        size, width = MODES[mode]
        x = data[:, :size]
        curve = fit(x, y, mask, ids[~held], ids[held], width, STEPS[-1], True)
        index = 1+int((curve[1:]/curve[0]).mean(1).argmin())
        steps = STEPS[index]
        print(mode, "inner", curve.numpy().round(3), "selected", steps, flush=True)
        out = torch.empty_like(y)
        for book in books.unique():
            test = books == book
            nets = fit(x, y, mask, ids[~test], ids[test], width, steps, False)
            with torch.no_grad():
                out[test] = torch.stack([m(x[test]).tanh() for m in nets]).mean(0)
            print("book", int(book), metrics(out[test], y[test], mask[test]).cpu().numpy().round(2))
        print("transfer", mode, metrics(out, y, mask).cpu().numpy().round(3),
              "base", metrics(torch.zeros_like(y), y, mask).cpu().numpy().round(3))
        nets = fit(x, y, mask, ids, None, width, steps, False)
        config = dict(width=width, size=size, states=[m.cpu().state_dict() for m in nets],
                      steps=steps, seeds=list(SEEDS), scale=list(SCALE))
        state = dict(parent, resets=config, relative=dict(parent["relative"], reset_level=True))
        (root/mode).mkdir()
        torch.save(state, root/mode/"attention.pt")
        torch.save(out.cpu(), root/mode/"transfer.pt")
        print("complete", mode, round(time.monotonic()-start, 2), "s",
              torch.cuda.max_memory_allocated()//2**20, "MiB", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = cli.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    run(args.root, args.modes)
