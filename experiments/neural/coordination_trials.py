#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare shared and independent sentence encoders on actual synthesis errors."""

import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.cadence_trials import WORK, sample, targets, UNITS
from experiments.neural.response_data import inner
from experiments.neural.transition_playback import freeze
from inference.models.reading_coordination import Coordination, lengths

SEEDS = (601, 602, 603, 604)
STEPS = (0, 5, 15, 40, 100, 200)


def collect(folder, silence):
    groups = [[], []]
    for key, record in sample(True).items():
        x, delta, mask = targets(folder, key, record, silence, True)
        rows = torch.tensor(np.column_stack((x, delta/UNITS, mask)), dtype=torch.float32)
        if not torch.isfinite(rows).all():
            raise ValueError(f"Invalid targets for {key}")
        groups[inner(record[0])].extend(rows.split(lengths(record[2])))
    return groups


def pack(group):
    values = torch.nn.utils.rnn.pad_sequence(group, batch_first=True).cuda()
    size = torch.tensor([len(row) for row in group], device="cuda")
    valid = torch.arange(values.size(1), device="cuda") < size[:, None]
    print("sentences", len(group), "words", int(size.sum()), "max", values.size(1))
    return values[..., :-8], valid, values[..., -8:-4], values[..., -4:]


def errors(pred, real, mask, movement):
    def mean(value, weights):
        return (value*weights).sum((0, 1))/weights.sum((0, 1)).clamp_min(1)

    def robust(x, w):
        terms = mean(F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none", beta=.45), w)
        return terms[0]+terms[1:3].mean()+terms[3]

    residual = pred-real
    loss = robust(residual, mask)
    if movement:
        loss = loss+movement*robust(residual.diff(dim=1), mask[:, 1:]*mask[:, :-1])
    return loss, mean(residual.abs(), mask)


def fit(train, held, shared, movement, seed):
    torch.manual_seed(seed)
    model = Coordination(shared).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, fused=True)
    checkpoints, curve = [], []
    for step in range(STEPS[-1]+1):
        if step:
            model.train()
            ids = torch.randint(len(train[0]), (64,), device="cuda")
            x, valid, y, mask = (v[ids] for v in train)
            opt.zero_grad(set_to_none=True)
            loss, _ = errors(model(x, valid), y, mask, movement)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        if step in STEPS:
            model.eval()
            with torch.no_grad():
                curve.append(errors(model(*held[:2]), *held[2:], 0)[1].cpu())
            checkpoints.append({k:v.cpu() for k, v in model.state_dict().items()})
    return checkpoints, torch.stack(curve)


def run(root, prepare):
    root.mkdir(exist_ok=True)
    parent = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    if prepare:
        freeze(parent, sample(True), root/"train")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    path = root/"training.pt"
    if not path.exists():
        torch.save(collect(root/"train", parent["vocab"]["#"]), path)
    train, held = map(pack, torch.load(path, weights_only=True, map_location="cpu"))
    for name, shared, movement in (("split", False, 0.), ("joint", True, 0.), ("motion", True, .5)):
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        states, curves = zip(*(fit(train, held, shared, movement, seed) for seed in SEEDS))
        mean = torch.stack(curves).mean(0)
        score = (mean/mean[0]) @ torch.tensor([1., .5, .5, 1.])
        i = int(score.argmin())
        model = Coordination(shared).cuda().eval()
        selected = [c[i] for c in states]
        with torch.no_grad():
            preds = []
            for weights in selected:
                model.load_state_dict(weights)
                preds.append(model(*held[:2]))
            stats = errors(torch.stack(preds).mean(0), *held[2:], 0)[1].cpu()
        print(name, sum(p.numel() for p in model.parameters()), "seconds", round(time.monotonic()-start, 2),
              "MiB", torch.cuda.max_memory_allocated()//2**20)
        print("curve", (mean.numpy()*UNITS).round(4))
        print("selected", STEPS[i], (stats.numpy()*UNITS).round(4), flush=True)
        if i:
            cfg = dict(shared=shared, states=selected, scale=[1.]*4, steps=STEPS[i], seeds=list(SEEDS))
            cadence = dict(parent["cadence"], coordination=cfg)
            relative = dict(parent["relative"], cadence=dict(parent["relative"]["cadence"], coordination=cfg))
            (root/name).mkdir()
            torch.save(dict(parent, cadence=cadence, relative=relative), root/name/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--prepare", action="store_true", help="Freeze all training readings first")
    args = cli.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)
    run(args.root, args.prepare)
