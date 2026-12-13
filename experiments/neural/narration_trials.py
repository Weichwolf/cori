#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Predict the residual style of a quotation with different context budgets."""

import argparse
import hashlib
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.style_data import dialogue_records, WORK
from experiments.neural.style_targets import original, generated, difference, UNITS
from inference.models.reading_narration import MODES, inputs, select, network

STEPS = (0, 5, 15, 40, 100, 200)
SEEDS = (541, 542, 543, 544)


@torch.inference_mode()
def collect(folder, vocab):
    rows = []
    for key, record in dialogue_records(WORK/"dash-joins", False).items():
        held = hashlib.sha256(record[0].encode()).digest()[0] < 51
        spans, x = inputs(record[2])
        real = original(record, True)
        pred = generated(folder/"inverted", key, vocab)
        for i, (a, b, _) in enumerate(spans):
            error = difference(real, pred, a, b)
            if error is not None:
                rows.append((held, x[i], torch.tensor(error/UNITS, dtype=torch.float32)))
    h, x, y = zip(*rows)
    return torch.tensor(h), torch.stack(x), torch.stack(y)


def fit(x, y, held, width, seed, steps, full=False):
    torch.manual_seed(seed)
    model = network(x.size(1), width).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.006)
    train = ~held if not full else torch.ones_like(held)
    a, b = x[train], y[train].clamp(-3, 3)
    history = []
    for step in range(steps+1):
        if not full and step in STEPS:
            with torch.no_grad():
                pred = model.eval()(x[held]).clamp(-1, 1) if step else torch.zeros_like(y[held])
                history.append((pred-y[held]).abs().mean(0))
                model.train()
        if step == steps:
            break
        opt.zero_grad(set_to_none=True)
        loss = F.smooth_l1_loss(model(a), b, beta=.4)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
    return model.cpu().state_dict() if full else torch.stack(history)


def run(args):
    parent = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    path = args.folder/"narration.pt"
    if not path.exists():
        torch.save(collect(args.folder, parent["vocab"]), path)
    held, x, y = [v.cuda() for v in torch.load(path, weights_only=True)]
    print("fit, inner", int((~held).sum()), int(held.sum()), flush=True)
    print("cue counts", x[:, 7:19].sum(0).tolist(), flush=True)
    args.output.mkdir()
    for mode in MODES:
        data = select(x, mode)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        scores = torch.stack([fit(data, y, held, 32, seed, 200) for seed in SEEDS])
        errors = scores.mean(0)
        index = int(errors[:, :4].mean(1).argmin())
        print(mode, "seconds", round(time.perf_counter()-start, 2),
              "MiB", round(torch.cuda.max_memory_allocated()/2**20, 1), "best", STEPS[index],
              "curve", errors[:, :4].mean(1).cpu().numpy().round(4),
              "mae", (errors[index]*x.new_tensor(UNITS)).cpu().numpy().round(4),
              "baseline", (errors[0]*x.new_tensor(UNITS)).cpu().numpy().round(4), flush=True)
        if not index:
            continue
        states = [fit(data, y, held, 32, seed, STEPS[index], True) for seed in SEEDS]
        config = dict(mode=mode, width=32, states=states, steps=STEPS[index])
        dest = args.output/mode
        dest.mkdir()
        torch.save(dict(parent, style=dict(narration=config)), dest/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    torch.set_num_threads(1)
    run(cli.parse_args())
