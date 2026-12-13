#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare discrete acoustic groups and continuous chapter-relative prediction."""

import argparse
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.register_features import check, VALID
from inference.models.reading_modes import Register, STRUCTURE, HINTS, describe, encode, layout

STEPS = (0, 5, 15, 40, 100, 200)
SEEDS = (751, 752, 753, 754)
SCALE = (180., 2.5, 3., .024)


def targets(rows, device):
    tracks = []
    for row in rows:
        track = int(row["name"].split("-")[0])
        check(dict(id=row["name"], track=track, role="inventory"))
        if track in VALID:
            raise ValueError("Training inventory only")
        tracks.append(track)
    y = torch.tensor([r["y"] for r in rows])
    ids = torch.tensor(tracks)
    for t in ids.unique():
        mask = ids == t
        y[mask] -= y[mask].median(0).values
    return (y/torch.tensor(SCALE)).to(device), (ids%5 == 2).to(device)


def cluster(y, k):
    torch.manual_seed(750)
    candidates = []
    for _ in range(6):
        c = y[torch.randperm(len(y), device=y.device)[:k]]
        for _ in range(40):
            w = F.one_hot(torch.cdist(y, c).argmin(1), k).float()
            c = w.T@y/w.sum(0)[:, None].clamp_min(1)
        candidates.append((torch.cdist(y, c).amin(1).square().mean().item(), c))
    return min(candidates, key=lambda pair: pair[0])[1]


def fit(x, y, held, width, centres, seed, probes, save_step=None):
    torch.manual_seed(seed)
    net = Register(x.size(1), width, len(centres) if centres is not None else 4).to(x.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.006)
    train, test = x[~held], torch.cat([x[held], probes[:, :x.size(1)]])
    target = y[~held].clamp(-3, 3)
    if centres is not None:
        target = torch.cdist(target, centres).argmin(1)
    history = []
    for step in range(STEPS[-1]+1):
        if step == save_step:
            return net.cpu().state_dict()
        if step in STEPS:
            net.eval()
            with torch.no_grad():
                out = net(test)
                if centres is not None:
                    out = out.softmax(1)@centres
                history.append(out if step else torch.zeros_like(out))
            net.train()
        if step == STEPS[-1]:
            break
        optimizer.zero_grad(set_to_none=True)
        out = net(train)
        loss = (F.cross_entropy(out, target) if centres is not None else
                F.smooth_l1_loss(out, target, beta=.4))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
    return torch.stack(history)


def run(root):
    rows = json.loads((root/"data.json").read_bytes())
    x = torch.load(root/"features.pt", weights_only=True).cuda()
    y, held = targets(rows, x.device)
    training = y[~held].clamp(-3, 3)
    scale = x.new_tensor(SCALE)
    quote = x[held, 0].bool()
    print("held, quoted", held.sum(), quote.sum(), flush=True)
    centres = cluster(training, 6)
    ids = torch.cdist(training, centres).argmin(1)
    print("clusters", ids.bincount(), centres*scale)
    keys = (~held).nonzero().flatten()
    examples = [int(keys[torch.cdist(training, c[None]).argmin()]) for c in centres]
    print("exemplars", examples)
    utterance = '“Get out now!” she {}. He dropped the charger and ran.'
    probes = encode([describe(layout(utterance.format(w)), 0)
                     for w in ("said", "shouted", "whispered")], "cuda")
    scores = {}
    for k in (0, 6):
        for inputs, width in [(STRUCTURE, 48), (HINTS, 48), (HINTS+768, 48),
                              (x.size(1), 48), (x.size(1), 192)]:
            begin = time.monotonic()
            preds = torch.stack([fit(x[:, :inputs], y, held, width,
                                     centres if k else None, s, probes) for s in SEEDS])
            mean = preds.mean(0)
            error = (mean[:, :-3]-y[held]).abs()
            curve = error.mean((1, 2))
            idx = int(curve.argmin())
            key = f"{k}-{inputs}-{width}"
            scores[key] = mean[idx].cpu()
            print(key, "step", STEPS[idx], "curve", curve.cpu().numpy().round(4),
                  "quote", error[idx, quote].mean().item(),
                  "seeds", (preds[:, idx, :-3]-y[held]).abs().mean((1,2)).cpu().numpy().round(4),
                  "seconds", round(time.monotonic()-begin, 2))
            print("mae", (error[idx].mean(0)*scale).cpu().numpy().round(4),
                  "probe", ((mean[idx, -2:]-mean[idx, -3])*scale).cpu().numpy().round(4), flush=True)
    torch.save(scores, root/"predictions.pt")
    print("peak MiB", torch.cuda.max_memory_allocated()/2**20)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    torch.set_num_threads(1)
    run(cli.parse_args().root)
