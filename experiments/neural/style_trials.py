#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare direct text prediction with joint sentence style autoencoders."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.style_data import WORK
from inference.models.reading_style import Style, CUES, UNITS

STEPS = (0, 5, 15, 40, 100, 200)
SEEDS = (531, 532, 533, 534)


def objective(net, x, y):
    def distance(out, target):
        return F.smooth_l1_loss(out, target, beta=.4)
    if not hasattr(net, "encoder"):
        return distance(net(x), y)
    z = net.text(x)
    code = net.encoder(y)
    return (distance(net.decoder(z), y)+.5*distance(net.decoder(code), y)
            +.1*distance(z, code.detach()))


def fit(data, config, seed, steps, full):
    x, y, held = data
    torch.manual_seed(seed)
    net = Style(**config).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.008)
    if not config["semantic"]:
        x = x[:, :CUES]
    train = ~held if not full else torch.ones_like(held)
    a, b = x[train], y[train].clamp(-3, 3)
    history = []
    for step in range(steps+1):
        if not full and step in STEPS:
            net.eval()
            with torch.no_grad():
                pred = net(x[held]).clamp(-1, 1) if step else torch.zeros_like(y[held])
                history.append((pred-y[held]).abs().mean(0))
            net.train()
        if step == steps:
            break
        opt.zero_grad(set_to_none=True)
        objective_cost = objective(net, a, b)
        objective_cost.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
    if full:
        net.eval()
        with torch.no_grad():
            # Reconstruction diagnostics only on fitting material.
            oracle = net.reconstruct(b).clamp(-1, 1) if config["latent"] else None
        return net.cpu().state_dict(), oracle
    return torch.stack(history)


def run(args):
    rows = torch.load(args.data, weights_only=True)
    keys, indices, held, x, y = zip(*rows)
    data = torch.stack(x).cuda(), torch.stack(y).cuda(), torch.tensor(held, device="cuda")
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    args.output.mkdir()
    for label, semantic, latent, width in (("direct", False, 0, 32), ("two", False, 2, 32),
                                           ("four", False, 4, 32), ("bert", True, 0, 32),
                                           ("joined", True, 2, 32), ("wide", True, 4, 96)):
        config = dict(semantic=semantic, latent=latent, width=width)
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        curves = torch.stack([fit(data, config, seed, 200, False) for seed in SEEDS]).cpu().numpy()
        errors = curves.mean(0)
        score = errors[:, :4].mean(1)
        best = STEPS[score.argmin()]
        print(label, "steps", best, "seconds", round(time.perf_counter()-start, 2),
              "MiB", round(torch.cuda.max_memory_allocated()/2**20, 1),
              "curve", score.round(4), "initial", (errors[0]*UNITS).round(4),
              "best", (errors[score.argmin()]*UNITS).round(4), flush=True)
        if not best and not latent:
            continue
        states, gold = zip(*(fit(data, config, seed, best or 100, True) for seed in SEEDS))
        path = args.output/label
        path.mkdir()
        if latent:
            oracle = torch.stack(gold).mean(0).cpu()
            error = (oracle-data[1].cpu()).abs().mean(0).numpy()
            print(label, "fit reconstruction", (error*UNITS).round(4), flush=True)
            torch.save(list(zip(keys, indices, oracle)), path/"reconstruction.pt")
        if best:
            model = dict(config, states=list(states), steps=best)
            torch.save(dict(state, style=model), path/"attention.pt")
            if label in ("direct", "bert"):
                reporting(args.output, label)


def reporting(root, label):
    state = torch.load(root/label/"attention.pt", weights_only=True, map_location="cpu")
    folder = root/(label+"Tag")
    folder.mkdir()
    torch.save(dict(state, style=dict(state["style"], reporting=True)), folder/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    torch.set_num_threads(1)
    run(cli.parse_args())
