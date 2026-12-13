#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare full short units and both audible gaps using frozen readings only."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.join_score import collect, paired, sample, original, spans, WORK, measure
from inference.models.reading_asides import windows


def timing(data, ids):
    words, active, _, _, dt = data
    speech = np.bincount(words[active])*dt*1000
    left, right = [(ids[j]+1)//2 for j in (1, 6)]
    pauses = [measure(data, j) for j in (left, right)]
    gaps = np.array([p["ms"] for p in pauses])
    quiet = np.array([p["quiet30"] for p in pauses])
    return speech[left-1:right+1], gaps, quiet


def differences(base, reading):
    words, gaps, quiet = [y-x for x, y in zip(base, reading, strict=True)]
    speech = words[1:-1].sum()
    return dict(word=abs(words).mean(), gap=abs(gaps).mean(), quiet=abs(quiet).mean(),
                speech=speech, middle=speech+gaps.sum(), whole=words.sum()+gaps.sum())


def score(root, names, remainder):
    commas = collect(root, names, remainder)
    state = torch.load(WORK/"inverted/attention.pt", map_location="cpu", weights_only=True)
    silence = state["vocab"]["#"]
    rows = []
    for key, (name, parts, _, _) in sample(False, remainder).items():
        selected = list(windows([(r[4], r[5]) for r in parts]))
        if not selected:
            continue
        real = original(name, parts)
        audio = [spans(root/m, key, silence) for m in names]
        for _, j, ids in selected:
            target = timing(real, ids)
            errors = [differences(target, timing(d, ids)) for d in audio]
            row = dict(key=key, text=" ".join(parts[j][4]), length=len(parts[j][4]),
                       gaps=target[1].tolist(), overlap=any(i != j and set(ids).intersection(other)-{-1}
                                                           for _, i, other in selected))
            for field in errors[0]:
                row[field] = {m: e[field] for m, e in zip(names, errors)}
            rows.append(row)
    (root/"asides.json").write_text(json.dumps(rows, allow_nan=False))
    print(names)
    for label, group in (("all", rows), ("single", [r for r in rows if r["length"] == 1]),
                         ("overlap", [r for r in rows if r["overlap"]]),
                         ("long", [r for r in rows if max(r["gaps"]) >= 250]),
                         ("short", [r for r in rows if min(r["gaps"]) < 50]),
                         ("commas", commas)):
        if not group:
            continue
        fields = ("total", "quiet") if label == "commas" else ("word", "gap", "quiet", "speech", "middle", "whole")
        for field in fields:
            x = np.array([list(r[field].values()) for r in group])
            print(label, len(x), field, abs(x).mean(0).round(2))
            if field == "whole" or label == "all":
                print([paired(group, field, names[0], m) for m in names[1:]])
    for m in names[1:]:
        order = sorted(rows, key=lambda r: abs(r["whole"][m])-abs(r["whole"][names[0]]))
        for r in (order[0], order[-1]):
            print(m, r["key"], r["text"], round(r["whole"][names[0]]), round(r["whole"][m]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("models", nargs="+")
    cli.add_argument("--remainder", action="store_true")
    args = cli.parse_args()
    score(args.root, args.models, args.remainder)
