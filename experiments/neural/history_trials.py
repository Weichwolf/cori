#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Learn contextual prosody from complete passages and matched spoken trigrams."""

import argparse
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.rhythm_trials import range_loss, timing, WORK
from inference.models.reading_history import History, condition

MODES = {"local": (False, 0.), "past": (True, 0.), "paired": (True, .5), "strong": (True, 2.)}
STEPS = (0, 25, 50, 100, 200, 400, 800)


def load(path):
    cache = torch.load(path, map_location="cpu", weights_only=True)
    x = cache["x"]
    sizes = [len(p[0]) for p in cache["parts"]]
    pooled = torch.stack([t.mean(0) for t in x.split(sizes)])
    data = {k: cache[k].cuda() for k in ("clauses", "words", "groups", "rows", "split")}
    data["pooled"] = pooled.cuda()
    data["x"] = condition(x, cache["rows"][:, :5]).cuda()
    for i, pairs in enumerate(cache["pairs"]):
        if not (cache["split"][pairs[..., 0]] == i).all():
            raise ValueError("Mixed partitions in matched pairs")
    data["pairs"] = [p.cuda() for p in cache["pairs"][:2]]
    return data


def batch(net, data, indices):
    words = data["words"][indices]
    groups = data["groups"][indices]
    clause = data["clauses"][words]
    x = data["x"][words]
    pooled = data["pooled"][groups]
    scores, _ = net(x, pooled, clause)
    labels = data["rows"][words].masked_fill((words < 0)[..., None], 0)
    return scores, labels


def contrast(scores, rows, offsets):
    """Constrain the signed change between matching words in different passages."""
    n = len(offsets)
    seq = torch.arange(2*n, device=rows.device)[:, None]
    pos = offsets.reshape(-1, 1)+torch.arange(3, device=rows.device)
    x = rows[seq, pos]
    pred = scores[seq, pos]
    valid = torch.cat([(x[..., :1] > 0) & (x[..., 5:6] > 0),
                       (x[..., 3:5] >= 2) & (x[..., 8:10] >= 2)], -1)

    def changes(v):
        return v[1::2]-v[::2]

    def scaled(v):
        return torch.cat([v[..., :1].clamp_min(1).log()*5, v[..., 1:3]*2], -1)

    mask = valid[1::2] & valid[::2]
    actual = changes(scaled(x[..., 5:8]))
    estimate = changes(scaled(x[..., :3])+pred)
    delta = estimate-actual

    def average(y):
        return (y*mask).sum((0, 1))/mask.sum((0, 1)).clamp_min(1)

    loss = average(F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=.5, reduction="none")).mean()
    return loss, average(delta.abs()), average(estimate.abs())


def fit(data, mode, seed, width):
    torch.manual_seed(seed)
    contextual, weight = MODES[mode]
    net = History(width, contextual).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0015, fused=True)
    train, held = data["pairs"]
    ids = torch.where(data["split"] == 0)[0]
    eval_ids = torch.cat([held[..., 0].flatten(), torch.where(data["split"] == 1)[0]])
    saved, metrics = [], []
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for step in range(STEPS[-1]+1):
        if step:
            net.train()
            pairs = train[torch.randint(len(train), (32,), device="cuda")]
            other = ids[torch.randint(len(ids), (64,), device="cuda")]
            scores, labels = batch(net, data, torch.cat([pairs[..., 0].flatten(), other]))
            pitch = range_loss(labels, scores, 1.6)[0]
            duration = timing(labels, scores)[0]
            diff = contrast(scores, labels, pairs[..., 1])[0]
            loss = pitch+.5*duration+weight*diff
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
        if step in STEPS:
            net.eval()
            with torch.no_grad():
                scores, labels = batch(net, data, eval_ids)
                _, err, size = contrast(scores, labels, held[..., 1])
                scores, labels = scores[2*len(held):], labels[2*len(held):]
                pitch = range_loss(labels, scores, 1.6)[1]
                clock = timing(labels, scores)[1]
                metrics.append(torch.stack([clock[0], pitch[0], pitch[1], err[0]*200,
                                            err[1:].mean()*173.12, size[1:].mean()*173.12]).cpu())
                saved.append({k: v.cpu() for k, v in net.state_dict().items()})
    print(mode, seed, round(time.monotonic()-start, 2), torch.cuda.max_memory_allocated()//2**20, flush=True)
    return saved, torch.stack(metrics)


def run(args):
    args.output.mkdir()
    data = load(args.data)
    parent = torch.load(WORK/"inverted/attention.pt", map_location="cpu", weights_only=True)
    for mode in args.modes:
        saved, curves = zip(*(fit(data, mode, seed, args.width) for seed in args.seeds))
        curve = torch.stack(curves).mean(0)
        criterion = (curve[:, :5]/curve[0, :5]).mean(1)
        best = int(criterion[1:].argmin())+1
        print(mode, curve.numpy().round(3), "selected", STEPS[best], criterion.tolist(), flush=True)
        config = dict(width=args.width, history=True, contextual=MODES[mode][0], conditioned=True,
                      rhythm=True, mode="both", semantic=True, steps=STEPS[best], seeds=args.seeds,
                      states=[s[best] for s in saved])
        folder = args.output/mode
        folder.mkdir()
        torch.save(dict(parent, prominence=config), folder/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--width", type=int, default=128)
    cli.add_argument("--seeds", type=int, nargs="+", default=[661, 662, 663, 664])
    cli.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = cli.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("high")
    run(args)
