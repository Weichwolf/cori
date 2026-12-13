#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Test auxiliary word prominence losses with the existing sentence Transformer."""

import argparse
import os
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.peak_trials import features, ensemble
from training.fit.sentence_pitch import WORK, indices, fit, objective, examples

SEEDS = (581, 582, 583, 584)


def contrast(rows, scores, mode):
    keep = (rows[..., 3:5] >= 2) & (rows[..., 8:10] >= 2)
    diff = rows[..., 1:3]+.5*scores[..., 1:]-rows[..., 6:8]
    count = keep.sum(-1)
    valid = count > 0
    word = (diff*keep).sum(-1)/count.clamp_min(1)
    if mode == "step":
        delta = word.diff(dim=1)
        mask = valid[:, :-1] & valid[:, 1:]
    else:
        group = rows[..., 10].long()
        # A fixed reduction order avoids competing CUDA updates per clause.
        same = (group[:, :, None] == group[:, None, :]) & valid[:, None, :]
        size = same.sum(2)
        total = (same*word[:, None, :]).sum(2)
        delta = word-total/size.clamp_min(1)
        mask = valid & (size >= 2)
    loss = F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=.25, reduction="none")
    return (loss*mask).sum()/mask.sum().clamp_min(1)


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
    flags = torch.tensor([i == 0 for words, *_ in parts for i in range(len(words))])
    group = torch.zeros(len(rows), dtype=torch.long)
    for ids in (train.cpu(), held.cpu()):
        start = flags[ids].long().cumsum(1)-1
        group[ids[ids >= 0]] = start[ids >= 0]
    rows = torch.cat([rows, group[:, None]], 1).cuda()
    x = features(parts, rows, False)
    parent = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    torch.set_float32_matmul_precision("high")
    print("current", ensemble(parent["prominence"], x, rows, held).tolist())
    for mode in modes:
        print("mode", mode, flush=True)

        def criterion(r, s, weight):
            loss, stats = objective(r, s, weight)
            if mode != "plain":
                loss = loss+.7*contrast(r, s, mode)
            return loss, stats

        fits, curves = zip(*(fit(x, rows, train, held, 128, 2, 1.6, seed, 12, loss_fn=criterion)
                             for seed in SEEDS))
        mean = torch.stack(curves).mean(0)
        i = int((mean[:, 0]+.6*mean[:, 1]).argmin())
        epoch = fits[0][i][0]
        config = dict(parent["prominence"], states=[f[i][1] for f in fits], seeds=list(SEEDS), epoch=epoch)
        print("curve", mean.numpy().round(2))
        print("chosen", mode, epoch, ensemble(config, x, rows, held).tolist(), flush=True)
        if epoch:
            (root/mode).mkdir()
            torch.save(dict(parent, prominence=config), root/mode/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--cache", type=Path, default=WORK/"peak-data.pt")
    cli.add_argument("--modes", nargs="+", choices=("plain", "step", "clause"),
                     default=["plain", "step", "clause"])
    cli.add_argument("--deterministic", action="store_true")
    args = cli.parse_args()
    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(1)
    run(args.root, args.cache, args.modes)
