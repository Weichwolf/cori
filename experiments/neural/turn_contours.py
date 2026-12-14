# SPDX-License-Identifier: GPL-3.0-only
"""Learn centered pitch corrections on frozen seven-book mixed units."""

import argparse
from itertools import groupby
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from experiments.neural.restored_turns import folds
from experiments.neural.turn_register import attributed_rows, CENTS
from inference.models.reading_turn_contours import inputs, network, centered


def pack(rows):
    xs, ys, masks = [], [], []
    for track, q, x, base, offset, y, words in rows:
        sizes = [len(list(g)) for _, g in groupby(q)]
        valid = (base[:, 3:] >= 2) & (y[..., 1] >= 2)
        delta = y[..., 0]-base[:, 1:3]-offset[:, None]
        for a, v, d in zip(inputs(x, base, offset, sizes, q[0]), valid.split(sizes),
                           delta.split(sizes), strict=True):
            if v.any(1).sum() < 3:
                continue
            xs.append(a)
            ys.append(d)
            masks.append(v)
    return [pad_sequence(items, batch_first=True).cuda() for items in (xs, ys, masks)]


def average(x, mask):
    return (x*mask).sum((1, 2))/mask.sum((1, 2))


def errors(shift, data):
    _, d, mask = data
    residual = d-shift[..., None]
    return average((residual-average(residual, mask)[:, None, None]).abs(), mask)


def summary(shift, data):
    speech = data[0][:, 0, 0].bool()
    cost = errors(shift, data)*CENTS
    return [round(float(part.mean()), 2) for part in (cost, cost[~speech], cost[speech])]


def fit(folder, output):
    torch.set_num_threads(1)
    rows = attributed_rows(torch.load(folder/"data.pt", weights_only=True), folder/"controls.pt")
    train, dev, test = map(pack, folds(rows)[1:])
    parent = torch.load(folder/"seven/cue.pt", map_location="cpu", weights_only=True)
    for data in (train, dev, test):
        print(data[0].shape, summary(torch.zeros_like(data[0][..., 0]), data), flush=True)
    output.mkdir(exist_ok=True, parents=True)
    for name, size, width in (("local", 12, 16), ("lexical", train[0].shape[-1]-772, 32),
                              ("semantic", train[0].shape[-1], 48)):
        states, preds, scores = [], [], []
        for seed in range(1401, 1404):
            torch.manual_seed(seed)
            net = network(size, width).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=.003)
            curve = []
            best = float("inf")
            for step in range(1, 401):
                net.train()
                loss = errors(centered(net, train[0][..., :size]), train).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                if step in (10, 25, 50, 100, 200, 400):
                    net.eval()
                    with torch.no_grad():
                        cost = float(errors(centered(net, dev[0][..., :size]), dev).mean()*CENTS)
                        curve.append(round(cost, 2))
                        if cost < best:
                            best, chosen = cost, step
                            weights = {k: v.cpu() for k, v in net.state_dict().items()}
            print(name, seed, curve, chosen, flush=True)
            net.load_state_dict(weights)
            states.append(weights)
            with torch.no_grad():
                scores.append(centered(net, dev[0][..., :size]))
                preds.append(centered(net, test[0][..., :size]))
        print(name, "selection", summary(torch.stack(scores).mean(0), dev),
              "check", summary(torch.stack(preds).mean(0), test), flush=True)
        parent["word_accents"]["turn_register"]["shape"] = dict(size=size, width=width, states=states)
        torch.save(parent, output/(name+".pt"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    fit(**vars(cli.parse_args()))
