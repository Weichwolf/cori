#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Audit frozen comma timings, quiet intervals and contiguous speech phones."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.cadence_data import sample, WORK
from experiments.neural.transition_playback import paired, reference
from experiments.neural.reset_targets import original
from experiments.neural.turn_score import spans, measure


def values(data, index):
    words, active, _, _, dt = data
    info = measure(data, index)
    left, right = [((words == j) & active).sum()*dt*1000 for j in (index-1, index)]
    if min(left, right) <= 0:
        raise ValueError("Missing word")
    return dict(left=left, right=right, gap=info["ms"], total=left+right+info["ms"],
                quiet=info["quiet30"])


def collect(root, names, remainder):
    panel = sample(False, remainder)
    for key in panel:
        for model in names:
            for ext in (".wav", ".npy", ".gain.npy"):
                if not (root/model/(key+ext)).is_file():
                    raise ValueError(f"Freeze all readings first, missing {model}/{key}{ext}")
    silence = torch.load(WORK/"inverted/attention.pt", map_location="cpu", weights_only=True)["vocab"]["#"]
    rows = []
    for key, (name, group, text, flags) in panel.items():
        generated = []
        phones = None
        for m in names:
            x = np.load(root/m/(key+".npy"))
            first = x[:, -1] < -1+2/(7*np.exp(x[:, -2]))
            seq = x[first & (x[:, 2] != silence), :8]
            if generated and not np.array_equal(seq, phones):
                raise ValueError("Speech phone sequence changed")
            phones = seq
            generated.append(spans(root/m, key, silence))
        reference(name, group, root/(key+".wav"), WORK/"dash-joins")
        real = original(name, group)
        index = 0
        for i, part in enumerate(group[:-1]):
            index += len(part[4])
            if part[5] != ",":
                gaps = [measure(d, index)["ms"] for d in generated]
                if len(set(gaps)) != 1:
                    raise ValueError("Non-comma gap changed")
                continue
            target = values(real, index)
            estimates = [values(d, index) for d in generated]
            row = dict(key=key, index=index, word=part[4][-1], actual=target,
                       adjacent=bool((i and len(part[4]) == 1 and group[i-1][5] == ",") or
                                     (i+2 < len(group) and len(group[i+1][4]) == 1 and group[i+1][5] == ",")))
            for field, y in target.items():
                row[field] = {m: v[field]-y for m, v in zip(names, estimates)}
            rows.append(row)
    (root/"joins.json").write_text(json.dumps(rows, allow_nan=False))
    return rows


def connections(rows, name):
    """Report exact zero-gap recall and false links over long reference pauses."""
    zeros = [r for r in rows if r["actual"]["gap"] == 0]
    long = [r for r in rows if r["actual"]["gap"] >= 250]

    def gap(row):
        return row["actual"]["gap"]+row["gap"][name]

    hits = sum(gap(r) == 0 for r in zeros)
    calls = sum(gap(r) == 0 for r in rows)
    false = [(r["key"], r["word"], r["actual"]["gap"]) for r in long if gap(r) < 50]
    print(name, "hits", hits, "of", len(zeros), "calls", calls, "false over", len(long), false)


def report(rows, names):
    print(names)
    for name in names:
        connections(rows, name)
    for label, subset in (("all", rows), ("flow", [r for r in rows if r["actual"]["gap"] < 50]),
                          ("long", [r for r in rows if r["actual"]["gap"] >= 250]),
                          ("adjacent", [r for r in rows if r["adjacent"]])):
        if not subset:
            continue
        for field in ("left", "gap", "right", "total", "quiet"):
            x = np.array([list(r[field].values()) for r in subset])
            print(label, len(x), field, abs(x).mean(0).round(2), "bias", x.mean(0).round(2))
            if field == "total" or label == "all":
                print([paired(subset, field, names[0], m) for m in names[1:]])
    for m in names[1:]:
        order = sorted(rows, key=lambda r: abs(r["total"][m])-abs(r["total"][names[0]]))
        for r in (order[0], order[-1]):
            print(m, r["key"], r["word"], r["total"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("models", nargs="+")
    cli.add_argument("--remainder", action="store_true")
    args = cli.parse_args()
    report(collect(args.root, args.models, args.remainder), args.models)
