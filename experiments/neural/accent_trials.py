#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit phrase-level pitch corrections and measure the shape of stressed vowels."""

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import load_network
from training.corpus.clause_batches import load, Batches
from inference.frontend.clauses import WIDTH, STRESS_WIDTH
from training.corpus.splits import VALID
from inference.frontend.lexical_stress import load as stress_positions
from inference.models.reading_accent import Accent
from inference.frontend.lexical_features import GROUPS, lexical

CONTENT = 10+len(lexical(""))+len(GROUPS)


@torch.no_grad()
def prepare(work, state):
    vocab, rows, _, train, validation = load(
        work/"control-all", work/"clause-units.json", "cuda", VALID, work/"mel22",
        stress_positions(work/"hard20/stress.dict"))
    if state["vocab"] != vocab or state.get("stress") or "questions" in state or "accent" in state:
        raise ValueError("Expected the Duet text features")
    net = load_network(state).cuda()
    groups = [{int(k): v for k, v in b.groups.items()} for b in (train, validation)]
    return rows, predict_controls(net, rows[:, :-1], groups), *groups


@torch.no_grad()
def predict_controls(net, rows, groups):
    cache = torch.empty(len(rows), 3, device=rows.device)
    for batches in groups:
        for width, spans in sorted(batches.items()):
            offsets = torch.arange(width, device=rows.device)
            for batch in spans.split(max(1, 16384//int(width))):
                start, length = batch.unbind(1)
                valid = offsets < length[:, None]
                indices = (start[:, None]+offsets).masked_fill(~valid, 0)
                x = rows[indices].float().masked_fill(~valid[..., None], 0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, _, pitch, voice, energy = net(x, valid)
                values = torch.stack((pitch, voice.sigmoid(), energy), -1)
                cache[indices[valid]] = values[valid]
    return cache


def nuclei(rows):
    extra = rows[..., 10+WIDTH:10+WIDTH+STRESS_WIDTH]
    # Treat single-vowel content words as potential accents.
    single = (extra[..., 6] == .25) & (rows[..., CONTENT] == 1)
    return (extra[..., 3] == 1) & ((extra[..., 8] == 1) | single)


def curves(rows, valid):
    """Seven positions from the first to last frame of a fully voiced nucleus."""
    duration = (7*rows[..., -3].exp()).round().long()
    first = rows[..., -2] < -1+2/duration.clamp_min(1)
    start = valid & first & nuclei(rows) & (duration >= 7)
    b, t = start.nonzero(as_tuple=True)
    offsets = torch.linspace(0, 1, 7, device=rows.device)
    ix = t[:, None]+((duration[b, t]-1)[:, None]*offsets).round().long()
    ix = ix.clamp_max(rows.size(1)-1)
    keep = (valid[b[:, None], ix] & (rows[b[:, None], ix, -1] > 0)).all(1)
    return b[keep, None], ix[keep]


def objective(y, target, voiced, x, mode):
    error = y-target
    mae = (error.abs()*voiced).sum()/voiced.sum().clamp_min(1)
    if mode == "plain":
        return mae
    accent = (nuclei(x) & voiced).float()
    cost = mae
    for lag in (3, 7, 13):
        active = accent[:, lag:]*voiced[:, :-lag]
        diff = y[:, lag:]-y[:, :-lag]
        goal = target[:, lag:]-target[:, :-lag]
        delta = (diff-goal).abs()
        if mode == "range":
            delta = delta+.7*(diff.abs()-goal.abs()).abs()
        count = active.sum().clamp_min(1)
        cost = cost+.25*(delta*active).sum()/count
        if mode in ("spread", "phrase"):
            # Match typical movement at each scale without forcing the sign.
            gap = diff.abs().clamp_max(2)-goal.abs().clamp_max(2)
            cost = cost+.15*((gap*active).sum()/count).abs()
    if mode == "phrase":
        # Reward the slower, cross-word variation separately from short intervals.
        def pool(z):
            return torch.nn.functional.avg_pool1d(z[:, None], 31, 8, 15).squeeze(1)
        weights = pool(voiced.float())
        total = weights.sum(1).clamp_min(.01)

        def variation(z):
            smooth = pool(z*voiced)/weights.clamp_min(.01)
            centre = (smooth*weights).sum(1)/total
            return ((smooth-centre[:, None]).abs()*weights).sum(1)/total

        cost = cost+.55*(variation(y)-variation(target)).abs().mean()
    return cost


def forward(net, rows, cache, ids):
    valid = ids >= 0
    x = rows[ids].float().masked_fill(~valid[..., None], 0)
    p, prob, energy = cache[ids].masked_fill(~valid[..., None], 0).unbind(-1)
    y = p if net is None else net(x[..., :-1], valid, p, prob, energy)
    hz = x[..., -1]
    return y, 5*(hz.clamp_min(1)/194).log(), hz > 0, x


@torch.no_grad()
def evaluate(net, rows, cache, groups):
    errors, samples = [], []
    for width, spans in groups.items():
        start, length = spans.unbind(1)
        clock = torch.arange(width, device=rows.device)
        ids = torch.where(clock < length[:, None], start[:, None]+clock, -1)
        y, target, voiced, x = forward(net, rows, cache, ids)
        errors.append((y-target)[voiced].abs())
        idx = curves(x, ids >= 0)
        samples.append(torch.stack([y[idx], target[idx]], 0))
    cents = 240/math.log(2)
    y, target = torch.cat(samples, 1)*cents
    peak, at = y.max(-1)
    high, when = target.max(-1)
    release, fall = peak-y[:, -1], high-target[:, -1]
    span, extent = peak-y.min(-1).values, high-target.min(-1).values
    scores = [torch.cat(errors).mean()*cents, (y-target).abs().mean(), (peak-high).abs().mean(),
              (at-when).abs().float().mean()/6, (release-fall).abs().mean(),
              release.mean(), fall.mean(), span.mean(), extent.mean()]
    return len(y), [round(s, 3) for s in torch.stack(scores).tolist()]


def train(state, data, folder, mode, seed, steps, architecture="base"):
    rows, cache, groups, validation = data
    batches = Batches({k: v.cpu().tolist() for k, v in groups.items()}, "cuda")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Accent(local=architecture == "detail", phrase=architecture == "split").cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.001, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00008)
    folder.mkdir()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    best = float("inf")
    for step in range(1, steps+1):
        net.train()
        ids = batches.sample(8192, rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = objective(*forward(net, rows, cache, ids), mode)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        schedule.step()
        if step % 250 == 0 or step == steps:
            count, scores = evaluate(net.eval(), rows, cache, validation)
            end.record()
            end.synchronize()
            print(architecture, mode, seed, step, count, scores,
                  round(start.elapsed_time(end)/1000, 2), torch.cuda.max_memory_allocated()//2**20,
                  flush=True)
            value = scores[0]+scores[1]+.5*scores[2]+scores[4]
            if value < best:
                best = value
                candidate = dict(state, accent=net.state_dict(), accent_mode=mode, accent_seed=seed,
                                 accent_step=step, local_accent=architecture == "detail",
                                 phrase_accent=architecture == "split")
                torch.save(candidate, folder/"attention.pt")
                if mode == "spread" and architecture == "base":
                    sibling = folder.with_name(f"local{seed}")
                    sibling.mkdir(exist_ok=True)
                    torch.save(dict(candidate, local_accent=True), sibling/"attention.pt")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--steps", type=int, default=1500)
    cli.add_argument("--seeds", nargs="+", type=int, default=[325, 326])
    cli.add_argument("--modes", nargs="+", choices=["plain", "motion", "range", "spread"],
                     default=["plain", "motion", "range", "spread"])
    args = cli.parse_args()
    if args.steps < 1:
        cli.error("Expected positive training steps")
    torch.set_num_threads(1)
    state = torch.load(args.work/"duet/attention.pt", map_location="cpu", weights_only=True)
    args.output.mkdir()
    data = prepare(args.work, state)
    print("base", evaluate(None, data[0], data[1], data[3]), flush=True)
    for seed in args.seeds:
        for mode in args.modes:
            train(state, data, args.output/f"{mode}{seed}", mode, seed, args.steps)


if __name__ == "__main__":
    main()
