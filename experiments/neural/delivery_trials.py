#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Screen shared and independent delivery heads with matched hidden budgets."""

import argparse
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.delivery_data import WORK, SCALES
from inference.models.reading_delivery import Delivery, CUES

SEEDS = (741, 742, 743, 744)
STEPS = (0, 10, 30, 60, 120, 240)


def masked(error, mask):
    return error.masked_fill(~mask, 0).sum(0)/mask.sum(0).clamp_min(1)


def fit(x, y, held, args, seed, steps):
    torch.manual_seed(seed)
    model = Delivery(**args).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.008)
    train = ~held
    inputs = x[train]
    targets = y[train]
    valid = targets.isfinite()
    targets = targets.nan_to_num().clamp(-3, 3)
    test = x[held]
    history = []
    for step in range(steps+1):
        if step in STEPS and len(test):
            model.eval()
            with torch.no_grad():
                history.append(model(test).clamp(-1, 1) if step else torch.zeros_like(y[held]))
            model.train()
        if step == steps:
            break
        opt.zero_grad(set_to_none=True)
        cost = F.smooth_l1_loss(model(inputs), targets, beta=.4, reduction="none")
        masked(cost, valid).mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
    return torch.stack(history) if history else model.cpu().state_dict()


def screen(root):
    rows = torch.load(root/"train/delivery.pt", weights_only=True)
    _, _, held, x, y = zip(*rows)
    x = torch.stack(x).cuda()
    y = torch.stack(y).cuda()[:, 0]
    held = torch.tensor(held, device="cuda")
    truth = y[held]
    print(torch.cuda.get_device_name(), len(y), truth.isfinite().sum(0))
    print("bounded target floor on fitting rows",
          ((y[~held]-y[~held].clamp(-1, 1)).abs().nanmean(0).cpu().numpy()*SCALES).round(4))
    state = torch.load(WORK/"inverted/attention.pt", map_location="cpu", weights_only=True)
    for separate in (False, True):
        candidates = []
        for neighbours in (False, True):
            for width in (48, 192):
                begin = time.monotonic()
                args = dict(neighbours=neighbours, separate=separate, width=width)
                inputs = x if neighbours else x[:, :CUES]
                preds = torch.stack([fit(inputs, y, held, args, s, STEPS[-1]) for s in SEEDS])
                errors = (preds.mean(0)-truth).abs().nanmean(1)
                scores = errors.mean(-1)
                i = int(scores.argmin())
                candidates.append((float(scores[i]), STEPS[i], args, inputs))
                print(args, "curve", scores.cpu().numpy().round(5), "best", STEPS[i],
                      "base/selected", (errors[[0, i]].cpu().numpy()*SCALES).round(4),
                      "seeds", (preds[:, i]-truth).abs().nanmean(1).mean(1).cpu().numpy().round(4),
                      "seconds", round(time.monotonic()-begin, 2), flush=True)
        _, steps, args, inputs = min(candidates, key=lambda c: c[0])
        if not steps:
            continue
        states = [fit(inputs, y, torch.zeros_like(held), args, seed, steps) for seed in SEEDS]
        config = dict(states=states, args=args, silence=state["vocab"]["#"])
        state["style"] = dict(delivery=config)
        state["relative"]["delivery"] = config
        out = root/("separate" if separate else "shared")
        out.mkdir()
        torch.save(state, out/"attention.pt")
    print("peak MiB", torch.cuda.max_memory_allocated()/2**20)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    torch.set_num_threads(1)
    screen(cli.parse_args().root)
