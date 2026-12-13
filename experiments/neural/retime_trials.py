#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit identical neural mel residuals on predicted and matched inventory clocks."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.retime_data import WORK, split
from inference.models.reading_codec import Acoustic
from inference.models.vocoder import Vocoder, spectrum


def load(path):
    rows = torch.load(path, weights_only=True, map_location="cpu")
    groups = [[], []]
    for name, *values in rows:
        groups[split(name)].append(tuple(v.cuda() for v in values))
    return groups


def average(x, mask):
    return (x.abs().mean(-1)*mask).sum()/mask.sum().clamp_min(1)


def motion(x, target, mask):
    costs = []
    for lag in (1, 4, 12):
        pair = (mask[:, lag:] & mask[:, :-lag]).unsqueeze(-1)
        def speed(a):
            return ((a[:, lag:]-a[:, :-lag]).abs()*pair).sum(1)/pair.sum(1).clamp_min(1)
        costs.append((speed(x)-speed(target)).abs().mean())
    return torch.stack(costs).mean()


def batch(rows):
    from torch.nn.utils.rnn import pad_sequence
    h, mel, target, phase, flags = [pad_sequence(group, batch_first=True) for group in zip(*rows)]
    lengths = torch.tensor([len(r[0]) for r in rows], device=h.device)
    valid = torch.arange(h.size(1), device=h.device) < lengths[:, None]
    return h.float(), mel.float(), target.float(), phase.float(), flags, valid


@torch.no_grad()
def assess(net, batches):
    scores = []
    for h, x, y, phase, flags, valid in batches:
        pred = net(h, x, valid) if net else x
        matched = flags[..., 1]
        scores.append(torch.stack([average(pred-y, matched), average(pred-phase, flags[..., 2]),
                                   motion(pred, y, matched), average(pred-x, valid)]))
    return torch.stack(scores).mean(0).cpu().numpy()


def sample_plan(rows, seed, steps):
    rng = np.random.default_rng(seed)
    for step in range(steps):
        # Shared sets of complete passages on both clocks.
        yield rng.integers(len(rows), size=4).tolist()


def fit(train, batches, decoder, mode, seed, steps):
    torch.manual_seed(seed)
    net = Acoustic(train[0][0].shape[-1], "direct", 96).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.0006, fused=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    best = float("inf")
    for step, ids in enumerate(sample_plan(train, seed, steps), 1):
        net.train()
        h, x, y, phase, flags, valid = batch([train[i] for i in ids])
        mask = flags[..., 1]
        if mode in ("phase", "wave"):
            y, mask = phase, flags[..., 2]
        pred = net(h, x, valid)
        loss = average(pred-y, mask)+.12*motion(pred, y, mask)
        loss += .45*average((pred-x).square(), valid)
        if mode == "wave" and step%4 == 0:
            # Backpropagate through a whole passage without padded vocoder context.
            n = len(train[ids[0]][0])
            reconstructed = spectrum(decoder.synthesize(pred[:1, :n]))[:, :n]
            loss += .4*average(reconstructed-y[:1, :n], mask[:1, :n])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if step in (10, 30, 80, 160, steps):
            metrics = assess(net.eval(), batches)
            print(mode, seed, step, metrics.round(5), flush=True)
            score = metrics @ np.array([.5, .5, .12, .02])
            if score < best:
                best = score
                selected = dict(mode="direct", width=96, clock=mode, seed=seed, step=step,
                                weights={k: v.cpu() for k, v in net.state_dict().items()})
    print("selected", mode, seed, selected["step"], round(time.monotonic()-start, 2),
          torch.cuda.max_memory_allocated()//2**20, flush=True)
    return selected


def save_release(path):
    state = torch.load(path/"attention.pt", weights_only=True, map_location="cpu")
    state["acoustic"].update(clock="release", releases=True)
    folder = path.with_name("release")
    folder.mkdir()
    torch.save(state, folder/"attention.pt")


def run(args):
    train, held = load(args.root/"text.pt")
    aligned, _ = load(args.root/"aligned.pt")
    batches = [batch(held[i:i+4]) for i in range(0, len(held), 4)]
    print("parent", assess(None, batches), flush=True)
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    decoder = Vocoder("cuda")
    for seed in args.seeds:
        for mode in args.modes:
            config = fit(aligned if mode == "aligned" else train, batches, decoder, mode, seed, args.steps)
            path = args.root/"fit"/str(seed)/mode
            path.mkdir(parents=True)
            torch.save(dict(state, acoustic=config), path/"attention.pt")
            if mode == "text":
                save_release(path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--steps", type=int, default=320)
    cli.add_argument("--seeds", type=int, nargs="+", default=[722, 723])
    modes = ["aligned", "text", "phase", "wave"]
    cli.add_argument("--modes", nargs="+", choices=modes, default=modes)
    torch.set_num_threads(1)
    run(cli.parse_args())
