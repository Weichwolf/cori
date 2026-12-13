#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit Gaussian mixtures of sentence pitch trajectories on the inventory clock."""

import argparse
from functools import partial
import math
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.peak_trials import features, ensemble
from training.fit.sentence_pitch import WORK, indices, fit, examples, objective as range_loss
from inference.models.reading_prominence import condition
from inference.models.reading_mixture import Trajectories, choose


def likelihood(target, valid, means, sigma, logits):
    z = (target[:, None]-means)/sigma
    logp = -.5*z.square()-sigma.log()-.5*math.log(2*math.pi)
    joint = (valid[:, None]*logp).sum((2, 3))+logits.log_softmax(1)
    return -joint.logsumexp(1).sum()/valid.sum().clamp_min(1)


def loss(rows, outputs, weight):
    means, sigma, logits = outputs
    valid = (rows[..., 3:5] >= 2) & (rows[..., 8:10] >= 2)
    target = 2*(rows[..., 6:8]-rows[..., 1:3])
    nll = likelihood(target, valid, means, sigma, logits)
    # Preserve the range of the deployable expectation over components.
    objective = nll
    if weight:
        scores = torch.nn.functional.pad(choose(means, logits, "mean"), (1, 0))
        objective = nll+range_loss(rows, scores, weight)[0]
    with torch.no_grad():
        def cents(error):
            return (error.abs()*valid).sum()/valid.sum().clamp_min(1)*(120/math.log(2))

        top = choose(means, logits, "top")
        mean = choose(means, logits, "mean")
        prob = logits.softmax(1)
        diversity = ((means-mean[:, None]).square()*prob[:, :, None, None]).sum(1).sqrt()
        stats = torch.stack([1000*nll, cents(top-target), cents(mean-target),
                             cents(diversity), 100*prob.amax(1).mean()])
    return objective, stats


def run(root, seeds, sizes, width, epochs, spread):
    root.mkdir()
    path = WORK/"peak-data.pt"
    if not path.exists():
        state = torch.load(WORK/"punctS/selected/attention.pt", weights_only=True, map_location="cpu")
        state.pop("prominence")
        torch.save(examples(state), path)
    parts, rows = torch.load(path, weights_only=True, map_location="cpu")
    train, held = indices(parts, "cuda")
    # Keep development labels out of checkpoint selection.
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(640))
    inner, learn = train[order[:960]], train[order[960:]]
    # Exclude development labels from all loss calls. A separate audit evaluates held readings.
    base = rows[:, :5].cuda()
    rows = rows.cuda()
    rows[held[held >= 0], 5:] = 0
    print("train inner development", len(learn), len(inner), len(held))
    x = condition(features(parts, base, False), base)
    parent = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    torch.set_float32_matmul_precision("high")
    for k in sizes:
        print("components", k, flush=True)
        factory = partial(Trajectories, components=k)
        fits, curves = zip(*(fit(x, rows, learn, inner, width, 2, spread, seed, epochs,
                                 factory=factory, loss_fn=loss) for seed in seeds))
        curve = torch.stack(curves).mean(0)
        best = int(curve[:, 0].argmin())
        states = [f[best][1] for f in fits]
        print("chosen", k, fits[0][best][0], curve[best].tolist(), sum(t.numel() for t in states[0].values()))
        for choice in (["top"] if k == 1 else ["top", "mean", "second"]):
            config = dict(parent["prominence"], width=width, states=states, seeds=seeds,
                          conditioned=True, components=k, choice=choice, epoch=fits[0][best][0])
            name = ("range-" if spread else "")+f"k{k}-{choice}"
            folder = root/name
            folder.mkdir()
            torch.save(dict(parent, prominence=config), folder/"attention.pt")
            print("inner", name, ensemble(config, x, rows, inner).tolist(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--sizes", type=int, nargs="+", default=[1, 3, 6])
    cli.add_argument("--seeds", type=int, nargs="+", default=[641, 642, 643, 644])
    cli.add_argument("--width", type=int, default=128)
    cli.add_argument("--epochs", type=int, default=12)
    cli.add_argument("--spread", type=float, default=0.)
    args = cli.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(1)
    run(args.root, args.seeds, args.sizes, args.width, args.epochs, args.spread)
