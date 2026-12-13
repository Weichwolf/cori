# SPDX-License-Identifier: GPL-3.0-only
"""Train context-dependent pause prediction."""

import numpy as np
import torch
from torch import nn

from inference.models.reading_boundaries import LEVELS, best_per_clause, duration, features, inputs, logits, network
from inference.models.reading_breaks import parse
from training.fit.reading_breaks import units


def collect(work):
    x, gaps, group, held = [], [], [], []
    for k, (doc, row) in enumerate(parse(units(work))):
        valid, words, mark, previous, labels = row
        x.append(features(doc, words, mark, previous))
        gaps.extend(labels)
        group.extend([k]*len(labels))
        held.extend([valid]*len(labels))
    return tuple(torch.tensor(v) for v in (np.concatenate(x), gaps, group, held))


def report(scores, gaps, groups):
    positive = gaps >= 120
    order = scores.argsort(descending=True)
    y = positive[order]
    precision = y.cumsum(0)/torch.arange(1, len(y)+1)
    ap = precision[y].mean()
    brier = (scores-positive.float()).square().mean()
    print("AP/Brier", round(float(ap), 4), round(float(brier), 6), flush=True)
    selection = best_per_clause(scores, groups)
    for threshold in (.3, .4, .5, .6, .7):
        chosen = gaps[selection >= threshold]
        print(threshold, len(chosen), int((chosen >= 120).sum()), int((chosen == 0).sum()),
              "median", int(chosen.median()) if len(chosen) else None, flush=True)


def fit(x, target, test, seed, ordered=False):
    torch.manual_seed(seed)
    net = network(x.size(1), target.size(1)+int(ordered)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.003, fused=True)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    scores = []
    for epoch in range(1, 13):
        net.train()
        for batch in torch.randperm(len(x), device=x.device).split(1024):
            loss = nn.functional.binary_cross_entropy_with_logits(logits(net, x[batch], ordered), target[batch])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in (4, 8, 12):
            with torch.no_grad():
                scores.append(logits(net.eval(), test, ordered).sigmoid())
    end.record()
    end.synchronize()
    print(seed, round(start.elapsed_time(end)/1000, 2), torch.cuda.max_memory_allocated()//2**20, flush=True)
    return net.cpu().state_dict(), torch.stack(scores).cpu()


def train(data, folder, seeds):
    raw, gaps, groups, held = data
    print("counts", [(len(g), int((g >= 120).sum())) for g in (gaps[~held], gaps[held])])
    folder.mkdir()
    for name, contextual, levels in (("syntax1", False, (120,)), ("vector1", True, (120,)),
                                     ("syntax7", False, LEVELS), ("vector7", True, LEVELS),
                                     ("ordered", True, LEVELS)):
        ordered = name == "ordered"
        x = inputs(raw, contextual)
        y = (gaps[:, None] >= torch.tensor(levels)).float()
        print(name, x.size(1), flush=True)
        a, b, c = x[~held].cuda(), y[~held].cuda(), x[held].cuda()
        states, curves_by_seed = zip(*(fit(a, b, c, seed, ordered) for seed in seeds))
        mean = torch.stack(curves_by_seed).mean(0)
        curves = mean[:, :, levels.index(120)]
        for epoch, values in zip((4, 8, 12), curves):
            print("epoch", epoch, flush=True)
            report(values, gaps[held], groups[held])
        if levels == LEVELS:
            timing(mean[-1], gaps[held], groups[held])
        torch.save(dict(contextual=contextual, levels=levels, states=states, seeds=seeds, ordered=ordered),
                   folder/(name+".pt"))


def timing(prediction, gaps, groups):
    selected = best_per_clause(prediction[:, LEVELS.index(120)], groups) >= .5
    ms = torch.zeros_like(gaps, dtype=torch.float32)
    ms[selected] = torch.tensor([duration(s) for s in prediction[selected].tolist()], dtype=torch.float32)
    print("MAE zero / predicted ms", float(gaps.float().mean()), float((ms-gaps).abs().mean()),
          "new >35 ms", int((selected & (gaps <= 35)).sum()), flush=True)


def export(work, folder):
    state = torch.load(work/"context/attention.pt", weights_only=True, map_location="cpu")
    for name in ("syntax7", "vector7", "ordered"):
        bundle = torch.load(folder/(name+".pt"), weights_only=True, map_location="cpu")
        (folder/name).mkdir()
        torch.save(dict(state, boundaries=bundle), folder/name/"attention.pt")


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=[335, 336, 337, 338])
    args = cli.parse_args()
    torch.set_num_threads(1)
    train(collect(args.work), args.output, args.seeds)
    export(args.work, args.output)
