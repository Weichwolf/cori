#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit and evaluate paragraph duration from restored quotation transitions."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.paragraph_playback import WORK, records, offsets
from experiments.neural.pace_score import pauses
from experiments.neural.turn_playback import streamed
from experiments.neural.turn_score import spans, measure
from experiments.neural.transition_playback import reference, paired
from inference.models.reading_paragraphs import quote_network, quote_seams, duration
from inference.frontend.clauses import clauses

MODELS = ("inverted", "quoted")
SEEDS = (791, 792, 793)
STEPS = (25, 50, 100, 200, 400)


def panel(training, *, reopenings=True):
    return {f"{name}-{g[0][0]}": (name, g, text.replace("”?","?”").replace("”!","!”"), q)
            for name, g, text, q in
            records(WORK/"dash-joins", training=training, transitions=True, reopenings=reopenings)
            if "\n\n" in text}


def data(parent):
    rows = []
    for name, group, text, _ in panel(True).values():
        features = list(quote_seams(text))
        if not features:
            continue
        parts = list(clauses(text, complete=True))
        target = list(pauses(name, group))
        for i, _, x in features:
            left, mark = parts[i]
            right, end = parts[i+1]
            baseline = duration(left, mark, right, end, parent["paragraphs"])
            rows.append((name, x, target[i]["actual"], baseline))
    return rows


def fit(x, y, baseline, held, width, seed, *, steps, residual):
    torch.manual_seed(seed)
    net = quote_network(width).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.012)
    if residual:
        with torch.no_grad():
            net[-1].weight.zero_()
            net[-1].bias.zero_()
    else:
        baseline = torch.zeros_like(y)
    train = ~held
    check_steps = bool(held.any())
    curves = []
    for step in range(1, steps+1):
        opt.zero_grad(set_to_none=True)
        value = net(x[train]).flatten()+baseline[train]
        loss = torch.nn.functional.smooth_l1_loss(value, y[train], beta=.12)
        loss.backward()
        opt.step()
        if check_steps and step in STEPS:
            with torch.no_grad():
                curves.append((net(x[held]).flatten()+baseline[held]).clamp(.12, 2.))
    return torch.stack(curves) if curves else net.cpu().state_dict()


def train(parent, root):
    rows = data(parent)
    print("training quoted paragraph seams", len(rows), flush=True)
    (root/"training.json").write_text(json.dumps(rows))
    names, cues, gap, baseline = zip(*rows)
    held = torch.tensor([hashlib.sha256(n.encode()).digest()[0] < 51 for n in names], device="cuda")
    x = torch.tensor(cues, dtype=torch.float32, device="cuda")
    y = torch.tensor(gap, dtype=torch.float32, device="cuda")/1000
    base = torch.tensor(baseline, device="cuda")/1000
    print("groups", [(int(m.sum()), round(float(y[m].median()), 3))
                     for m in (~x[:, 10].bool(), ~x[:, 11].bool(), x[:, 12].bool(),
                               x[:, 10].bool() & x[:, 11].bool() & ~x[:, 12].bool())])
    print("inner", int(held.sum()), "baseline",
          float((torch.tensor(baseline, device="cuda")[held]-y[held]*1000).abs().mean()), flush=True)
    best = {}
    for residual in (False, True):
        for width in (4, 16, 48):
            start = time.monotonic()
            runs = [fit(x, y, base, held, width, seed, steps=STEPS[-1], residual=residual)
                    for seed in SEEDS]
            scores = (torch.stack(runs).mean(0)-y[held]).abs().mean(1)*1000
            j = int(scores.argmin())
            print(residual, width, scores.cpu().numpy().round(2), "seconds", round(time.monotonic()-start, 2))
            candidate = (float(scores[j]), width, STEPS[j])
            if residual not in best or candidate < best[residual]:
                best[residual] = candidate
    _, width, steps = best[True]
    weights = [fit(x, y, base, torch.zeros_like(held), width, seed, steps=steps, residual=True)
               for seed in SEEDS]
    print("selected residual", width, steps, flush=True)
    return dict(width=width, states=weights, residual=True)


def score(root, passages, silence):
    for name in MODELS:
        if any(not (root/name/(key+suffix)).is_file() for key in passages for suffix in (".wav", ".npy")):
            raise ValueError("Missing frozen reading")
    rows = []
    for key, (name, group, text, _) in passages.items():
        target = root/(key+".wav")
        reference(name, group, target, WORK/"dash-joins")
        clock = [spans(root/m, key, silence) for m in MODELS]
        a, b, left, right = group[0][0], group[-1][1], group[0][2], group[-1][3]
        with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as d:
            phones = d["idx"][a:b]
            original = (d["onset"][left:right].cumsum()[phones-left]-1, d["labels"][phones] != "#",
                        d["x"][a*160:b*160], 16000, .01)
        index = 0
        features = {pos: cue for _, pos, cue in quote_seams(text)}
        starts = offsets(text)
        for row in group[:-1]:
            index += len(row[4])
            if index not in starts or row[5] not in (".", "!", "?"):
                continue
            values = measure(original, index)
            rendered = [measure(c, index) for c in clock]
            errors = {f: dict(zip(MODELS, (m[f]-values[f] for m in rendered))) for f in values}
            rows.append(dict(key=key, index=index, features=features.get(index),
                             target=values, text=text, **errors))
    (root/"scores.json").write_text(json.dumps(rows, indent=2))
    for label, subset in (("all", rows), ("quote", [r for r in rows if r["features"]]),
                          ("reopened", [r for r in rows if r["features"] and r["features"][12]])):
        for field in ("ms", "quiet30"):
            values = np.abs([list(r[field].values()) for r in subset])
            print(label, field, len(subset), values.mean(0).round(2),
                  paired(subset, field, *MODELS))
    for r in sorted(rows, key=lambda r: abs(r["ms"]["quoted"])-abs(r["ms"]["inverted"]))[::len(rows)-1]:
        print(r["key"], r["index"], r["target"]["ms"], r["ms"], r["text"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.root.mkdir()
    state = torch.load(WORK/"inverted/attention.pt", map_location="cpu", weights_only=True)
    config = train(state, args.root)
    dev = panel(False)
    candidate = dict(state, paragraphs=dict(state["paragraphs"], quote=config))
    for name, model in zip(MODELS, (state, candidate)):
        folder = args.root/"models"/name
        folder.mkdir(parents=True)
        torch.save(model, folder/"attention.pt")
        streamed(model, dev, args.root/name)
        print("frozen", name, len(dev), flush=True)
    score(args.root, dev, state["vocab"]["#"])
