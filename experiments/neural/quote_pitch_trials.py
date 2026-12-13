#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare point and quantile predictions of quote pitch relative to narration."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.upper_data import WORK, VOWELS, VALID, check
from inference.models.reading_quote_pitch import Register, anchors, layout

SEEDS = (811, 812, 813)
STEPS = (20, 60, 120, 240)


def align(register, cache):
    rows = json.loads((register/"data.json").read_bytes())
    x, hz, folds = torch.load(cache, weights_only=True)
    if len(rows) != len(x):
        raise ValueError("Different training inventory")
    get_layout = lru_cache(maxsize=128)(layout)
    index = {}
    pairs = []
    for i, r in enumerate(rows):
        name, text, n = r["name"], r["text"], r["turn"]
        chapter = int(name.split("-")[0])
        check(dict(track=chapter, id=name, role="inventory"))
        if chapter in VALID or folds[i] != chapter%5:
            raise ValueError("Expected matching training chapter")
        key = (name, text, n)
        if key in index:
            index[key] = None
        else:
            index[key] = i
        for q, narrator in anchors(get_layout(text)):
            if q == n:
                pairs.append((i, key, (name, text, narrator)))
    ids = [(i, index[anchor], int(anchor[-1] < key[-1])) for i, key, anchor in pairs
           if index[key] is not None and index.get(anchor) is not None]
    quote, narrator, prev = torch.tensor(ids).T
    keep = (hz[quote] > 0).all(1) & (hz[narrator] > 0).all(1)
    quote, narrator, prev = quote[keep], narrator[keep], prev[keep]
    target = 4*torch.log2(hz[quote]/hz[narrator, :1])
    f = torch.cat([prev[:, None], x[quote]], 1)
    return f.cuda(), target.cuda(), folds[quote].cuda()


def fit(x, y, fold, inputs, quantiles, seed):
    torch.manual_seed(seed)
    model = Register(inputs, 64, 6 if quantiles else 2).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    train = fold != 4
    a, b = x[train, :inputs], y[train, None]
    q = x.new_tensor([.15, .5, .85] if quantiles else [.5])[None, :, None]
    held = x[~train, :inputs]
    states, values = [], []
    for step in range(1, STEPS[-1]+1):
        opt.zero_grad(set_to_none=True)
        z = model(a).reshape(len(a), -1, 2)
        error = b-z
        loss = torch.maximum(q*error, (q-1)*error).mean()
        if quantiles:
            loss += .15*(z[:, :-1]-z[:, 1:]).relu().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step in STEPS:
            model.eval()
            with torch.no_grad():
                values.append(model(held).reshape(len(held), -1, 2))
                states.append({k:v.cpu() for k,v in model.state_dict().items()})
            model.train()
    return states, torch.stack(values)


def run(root, register, upper):
    root.mkdir()
    x, y, fold = align(register, upper/"pitch.pt")
    held = fold == 4
    print("fit / held", int((~held).sum()), int(held.sum()), "negative relative median",
          int((y[:, 0] < 0).sum()), "negative relative peak", int((y[:, 1] < 0).sum()), flush=True)
    base = y[~held].median(0).values
    print("common baseline median / upper MAE", ((y[held]-base).abs().mean(0)*300).tolist())
    parent = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    parent["upper"] = torch.load(upper/"large-771.pt", weights_only=True)
    for mode, quantiles in (("point", False), ("interval", True)):
        best = None
        for size in (24, 792, 1560):
            start = time.monotonic()
            states, values = zip(*(fit(x, y, fold, size, quantiles, seed) for seed in SEEDS))
            estimate = torch.stack(values).mean(0)
            delta = (estimate[:, :, 1 if quantiles else 0]-y[held]).abs().mean(1)*300
            chosen = int(delta.mean(1).argmin())
            print(mode, size, STEPS[chosen], delta.cpu().numpy().round(2), "seconds",
                  round(time.monotonic()-start, 2), flush=True)
            criterion = float(delta[chosen].mean())
            if best is None or criterion < best[0]:
                best = criterion, size, [s[chosen] for s in states], estimate[chosen]
        _, size, states, prediction = best
        if quantiles:
            inside = (y[held] >= prediction[:, 0]) & (y[held] <= prediction[:, -1])
            print("interval coverage", inside.float().mean(0).tolist())
        config = dict(quantiles=quantiles, states=states, inputs=size, blend=.65,
                      vowels=[v for k,v in parent["vocab"].items() if k[0] in VOWELS],
                      silence=parent["vocab"]["#"])
        folder = root/mode
        folder.mkdir()
        torch.save(dict(parent, quote_pitch=config), folder/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("register", type=Path)
    cli.add_argument("upper", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.register, args.upper)
