#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare flat and hierarchical sentence heads with and without base pitch."""

import argparse
from functools import partial
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.peak_trials import features, ensemble
from training.fit.sentence_pitch import WORK, indices, fit, examples

from inference.models.reading_prominence import SentencePitch, condition

SEEDS = (591, 592, 593, 594)


def verify(root, previous, modes):
    """Compare selected tensors, ignoring checkpoint container metadata."""
    for mode in modes:
        a, b = [torch.load(folder/mode/"attention.pt", weights_only=True, map_location="cpu")["prominence"]
                for folder in (root, previous)]
        if a["epoch"] != b["epoch"] or a["seeds"] != b["seeds"]:
            raise ValueError(f"Different training schedule for {mode}")
        for x, y in zip(a["states"], b["states"], strict=True):
            if x.keys() != y.keys() or any(not torch.equal(x[k], y[k]) for k in x):
                raise ValueError(f"Different weights for {mode}")
        print("identical", mode, len(a["states"]), "models")


def run(root, path, modes):
    root.mkdir(exist_ok=True)
    if any((root/m).exists() for m in modes):
        raise FileExistsError("Use a new folder for each trial")
    if not path.exists():
        state = torch.load(WORK/"punctS/selected/attention.pt", weights_only=True, map_location="cpu")
        state.pop("prominence")
        torch.save(examples(state), path)
    parts, rows = torch.load(path, weights_only=True, map_location="cpu")
    train, held = indices(parts, "cuda")
    rows = rows.cuda()
    print("sentences", len(train), len(held), "words", len(rows))
    x = features(parts, rows, False)
    parent = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    torch.set_float32_matmul_precision("high")
    print("current", ensemble(parent["prominence"], x, rows, held).tolist())
    for mode in modes:
        print("mode", mode, flush=True)

        options = dict(conditioned=mode in ("conditioned", "both"), hierarchy=mode in ("hierarchy", "both"))
        data = condition(x, rows[:, :5]) if options["conditioned"] else x
        factory = partial(SentencePitch, **options)
        fits, curves = zip(*(fit(data, rows, train, held, 128, 2, 1.6, seed, 12, factory=factory)
                             for seed in SEEDS))
        mean = torch.stack(curves).mean(0)
        i = int((mean[:, 0]+.6*mean[:, 1]).argmin())
        epoch = fits[0][i][0]
        config = dict(parent["prominence"], states=[f[i][1] for f in fits], seeds=list(SEEDS), epoch=epoch, **options)
        print("curve", mean.numpy().round(2))
        print("chosen", mode, epoch, ensemble(config, data, rows, held).tolist(), flush=True)
        (root/mode).mkdir()
        torch.save(dict(parent, prominence=config), root/mode/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--cache", type=Path, default=WORK/"peak-data.pt")
    modes = ["plain", "conditioned", "hierarchy", "both"]
    cli.add_argument("--modes", nargs="+", choices=modes, default=modes)
    cli.add_argument("--verify", type=Path, help="Compare with a previous sweep after fitting")
    args = cli.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(1)
    run(args.root, args.cache, args.modes)
    if args.verify:
        verify(args.root, args.verify, args.modes)
