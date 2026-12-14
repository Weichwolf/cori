# SPDX-License-Identifier: GPL-3.0-only
"""Fit Vocos input corrections to local spectrotemporal patch distributions."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from experiments.neural.retime_freeze import split
from experiments.neural.vocos_harmonics import aligned_mel, amplitude, inventory_passages
from inference.cli import WORK, load_network
from inference.models.vocoder import SIZE, slaney
from inference.models.vocos_decoder import MelInputAdapter, move_centres
from inference.readers import DEFAULT


@torch.no_grad()
def examples(parent):
    reader = load_network(parent).cuda().eval()
    window = torch.hann_window(SIZE, device="cuda")
    bank = slaney().cuda()
    groups = [[], []]
    for key, name, parts, wave, mel in inventory_passages():
        native = (amplitude(wave[None], window) @ bank).clamp_min(1e-5).log()[0]
        predicted = move_centres(aligned_mel(reader, parent["vocab"], name, parts, mel))[0]
        groups[split(name)].append((predicted, native))
    return groups


def packed(group):
    x, y = zip(*group)
    lengths = torch.tensor(list(map(len, x)), device=x[0].device)
    a, b = [pad_sequence(rows, batch_first=True, padding_value=-11.51) for rows in (x, y)]
    index = torch.arange(a.shape[1], device=a.device)[None]
    mask = (index >= 4) & (index < lengths[:, None]-4) & (b.amax(2) > -4.5)
    return a, b, mask


def directions(count, generator, device):
    filters = torch.randn(count, 1, 5, 5, generator=generator, device=device)
    filters -= filters.mean((2, 3), keepdim=True)
    return F.normalize(filters.flatten(1), dim=1).view_as(filters)


def distance(x, y, mask, filters):
    # Sort responses within each reading and frequency region independently.
    features = F.conv2d(torch.cat((x, y))[:, None], filters, stride=(2, 5), padding=(2, 0))
    keep = mask[:, None, ::2, None]
    a, b = features.chunk(2)

    def ordered(z):
        return z.masked_fill(~keep, 1000).sort(2).values

    error = (ordered(a)-ordered(b)).abs()
    return error.mean((1, 3)).sum(1).div(keep.sum((1, 2, 3)).clamp_min(1)).mean()


def losses(x, y, mask, filters):
    l1 = ((x-y).abs().mean(-1)*mask).sum()/mask.sum().clamp_min(1)
    return torch.stack([l1, distance(x, y, mask, filters)])


@torch.no_grad()
def validate(model, batches, filters):
    return torch.stack([losses(model(x) if model else x, y, m, filters)
                        for x, y, m in batches]).mean(0)


def run(root):
    root.mkdir(parents=True)
    torch.set_num_threads(1)
    parent = torch.load(WORK/"neural"/(DEFAULT+".pt"), weights_only=True, map_location="cpu")
    train, dev = examples(parent)
    checks = [packed(dev[i:i+6]) for i in range(0, len(dev), 6)]
    probe = directions(48, torch.Generator(device="cuda").manual_seed(1510), "cuda")
    baseline = validate(None, checks, probe)
    print(len(train), len(dev), "initial", baseline.tolist(), flush=True)
    for width, weight in ((48, 0.), (48, .5), (96, .5), (96, 1.5)):
        for seed in (1511, 1512):
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = MelInputAdapter(width).cuda()
            torch.nn.init.zeros_(model.layers[-1].weight)
            torch.nn.init.zeros_(model.layers[-1].bias)
            opt = torch.optim.AdamW(model.parameters(), lr=.001)
            start = time.monotonic()
            curve = []
            best = float("inf")
            for step in range(1, 601):
                x, y, mask = packed([train[i] for i in rng.choice(len(train), 6, replace=False)])
                loss, texture = losses(model(x), y, mask, directions(12, None, "cuda"))
                opt.zero_grad()
                (loss+weight*texture).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                if step in (25, 75, 150, 300, 600):
                    l1, patch = validate(model, checks, probe).tolist()
                    curve.append([round(l1, 4), round(patch, 4)])
                    if l1+.5*patch < best:
                        best, choice = l1+.5*patch, step
                        weights = {k: v.cpu() for k, v in model.state_dict().items()}
            print(width, weight, seed, curve, choice, round(time.monotonic()-start, 2), flush=True)
            torch.save(dict(width=width, weights=weights), root/f"{width}-{weight:g}-{seed}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
