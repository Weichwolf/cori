# SPDX-License-Identifier: GPL-3.0-only
"""Predict pause probabilities and gap length using contextual token representations."""

import numpy as np
import torch
from torch import nn

from reading_breaks import describe, parse, syntax, units


def features(doc, words, mark, previous):
    base = np.asarray([describe(words, i, mark, previous)+syntax(doc, i)
                       for i in range(2, len(words)-1)], dtype=np.float32)
    if doc.tensor.shape != (len(words), 96):
        raise ValueError("Expected spaCy English small contextual features")
    return np.column_stack([base, doc.tensor[1:-2], doc.tensor[2:-1]])


def collect(work):
    x, gaps, group, held = [], [], [], []
    for k, (doc, row) in enumerate(parse(units(work))):
        valid, words, mark, previous, labels = row
        x.append(features(doc, words, mark, previous))
        gaps.extend(labels)
        group.extend([k]*len(labels))
        held.extend([valid]*len(labels))
    return tuple(torch.tensor(v) for v in (np.concatenate(x), gaps, group, held))


LEVELS = (40, 80, 120, 180, 240, 320, 500)


def network(size, outputs):
    return nn.Sequential(nn.Linear(size, 96), nn.SiLU(), nn.Dropout(.2),
                         nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, outputs))


def inputs(x, contextual):
    return torch.cat([x[:, :-192], .25*x[:, -192:]], 1) if contextual else x[:, :-192]


def best_per_clause(p, groups):
    result = torch.zeros_like(p)
    for group in groups.unique_consecutive():
        ids = torch.where(groups == group)[0]
        i = ids[p[ids].argmax()]
        result[i] = p[i]
    return result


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


def logits(net, x, ordered):
    raw = net(x)
    if not ordered:
        return raw
    # Eight mutually exclusive gap bins. Compare mass on each side of every cut.
    below = raw.logcumsumexp(-1)[:, :-1]
    above = raw.flip(-1).logcumsumexp(-1).flip(-1)[:, 1:]
    return above-below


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


def probabilities(bundle, raw):
    x = inputs(raw, bundle["contextual"])
    preds = []
    ordered = bundle.get("ordered", False)
    for state in bundle["states"]:
        net = network(x.size(1), len(bundle["levels"])+int(ordered))
        net.load_state_dict(state)
        preds.append(logits(net.eval(), x, ordered).sigmoid())
    return torch.stack(preds).mean(0)


def duration(scores):
    # Invert the survival curve by linear interpolation at the median.
    # Independent outputs can cross. Anchor the interpolation at the
    # detection threshold so a selected pause always lasts at least 120 ms.
    levels = (0, *LEVELS)
    previous = 1.
    for i, current in enumerate(scores):
        if current < .5 and (i >= LEVELS.index(120) or scores[LEVELS.index(120)] < .5):
            fraction = (previous-.5)/(previous-current)
            return levels[i]+fraction*(levels[i+1]-levels[i])
        previous = current
    return levels[-1]


def timing(prediction, gaps, groups):
    selected = best_per_clause(prediction[:, LEVELS.index(120)], groups) >= .5
    ms = torch.zeros_like(gaps, dtype=torch.float32)
    ms[selected] = torch.tensor([duration(s) for s in prediction[selected].tolist()], dtype=torch.float32)
    print("MAE zero / predicted ms", float(gaps.float().mean()), float((ms-gaps).abs().mean()),
          "new >35 ms", int((selected & (gaps <= 35)).sum()), flush=True)


@torch.inference_mode()
def predict(text, bundle):
    from control_clause import clauses
    if tuple(bundle["levels"]) != LEVELS:
        raise ValueError("Expected all seven gap thresholds")
    rows = []
    previous, offset = "", 0
    for words, mark in clauses(text, complete=True):
        if len(words) >= 4:
            rows.append((offset, words, mark, previous))
        previous, offset = mark, offset+len(words)
    if not rows:
        return {}
    if bundle.get("sentence_context"):
        from reading_phrasing import score
        scores = score(text, rows, bundle)
    elif "semantic" in bundle:
        from reading_semantics import score
        scores = score(rows, bundle)
    else:
        data = [features(doc, *row[1:]) for doc, row in parse(rows)]
        scores = probabilities(bundle, torch.from_numpy(np.concatenate(data)))
    result = {}
    for row, block in zip(rows, scores.split([len(row[1])-3 for row in rows]), strict=True):
        if "spacing" in bundle:
            from reading_breaths import select
            peaks = select(block, bundle["threshold"], bundle["spacing"])
            result.update({row[0]+i+2: ms/1000 for i, ms in peaks.items()})
            continue
        p = block[:, LEVELS.index(120)]
        i = int(p.argmax())
        if p[i] >= .5:
            result[row[0]+i+2] = duration(block[i].tolist())/1000
    return result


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
