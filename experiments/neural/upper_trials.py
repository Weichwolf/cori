#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare upper pitch bands with a network shared across mel frequencies."""

import argparse
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.upper_data import WORK, VALID, check
from inference.models.reading_upper import Upper

SEEDS = (771, 772, 773)
STEPS = (0, 10, 30, 100, 300, 600)


def partition(root):
    rows = torch.load(root/"upper.pt", weights_only=True)
    parts = [], []
    for row in rows:
        name = row[0]
        track = int(name.split("-")[0])
        check(dict(track=track, id=name, role="inventory"))
        if track in VALID:
            raise ValueError("Training chapters only")
        parts[track%5 == 4].append(row)
    return parts


def data(rows):
    # A frame-local head shares the complete clause predictions from the frozen reader.
    mel, target, tone, voice, mask = [torch.cat([r[i] for r in rows]).cuda() for i in range(4, 9)]
    use = mask & (194*(tone/5).exp() > 398)
    return [v[use] for v in (mel, tone, voice, target)]


def loss(pred, target, contrast):
    err = F.smooth_l1_loss(pred, target, beta=.5)
    if contrast:
        err = err+contrast*F.smooth_l1_loss(pred.diff(dim=-1), target.diff(dim=-1), beta=.5)
    return err


def fit(parts, args, contrast, seed):
    torch.manual_seed(seed)
    net = Upper(**args).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.006)
    train, test = parts
    history, weights = [], []
    for step in range(STEPS[-1]+1):
        if step in STEPS:
            with torch.no_grad():
                out = net(*test[:3])
                delta = out-test[-1]
                hi = 194*(test[1]/5).exp() > 420
                history.append(torch.stack([delta.abs().mean(), delta[hi].abs().mean(),
                                            delta[hi].diff(dim=-1).abs().mean()]))
                weights.append({k: v.cpu() for k, v in net.state_dict().items()})
        if step == STEPS[-1]:
            break
        # Sample from all eligible frames of the intact training units.
        idx = torch.randint(len(train[0]), (256,), device="cuda")
        batch = [t[idx] for t in train]
        optimizer.zero_grad(set_to_none=True)
        loss(net(*batch[:3]), batch[-1], contrast).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
    return torch.stack(history), weights


def run(root):
    parts = list(map(data, partition(root)))
    print("frames", [len(p[0]) for p in parts])
    for key, harmonic, width, contrast in (("bands", False, 64, 0.), ("wide", False, 192, .5),
                                           ("shared", True, 32, 0.), ("edge", True, 32, .5),
                                           ("large", True, 64, .5)):
        args = dict(harmonic=harmonic, width=width)
        start = time.monotonic()
        trials = [fit(parts, args, contrast, seed) for seed in SEEDS]
        curves = torch.stack([t[0] for t in trials])
        score = curves[:, :, 1]+.5*curves[:, :, 2]
        i = int(score.mean(0).argmin())
        print(key, STEPS[i], "seconds", round(time.monotonic()-start, 2),
              "mean curves", curves.mean(0).T.cpu().numpy().round(4),
              "scores", score[:, i].cpu().numpy().round(4), flush=True)
        for seed, (_, weights) in zip(SEEDS, trials):
            torch.save(dict(args=args, weights=weights[i]), root/f"{key}-{seed}.pt")
    print("peak MiB", torch.cuda.max_memory_allocated()/2**20)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    torch.set_num_threads(1)
    run(cli.parse_args().root)
