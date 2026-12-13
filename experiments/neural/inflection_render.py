#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze within-turn networks against the same direct register model."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.register_render import WORK, SEEDS, targets, fit, freeze, records, alternatives, layout
from experiments.neural import inflection_trials as trial

MODELS = ("direct", "shape", "span")


def panels():
    data = records(WORK/"dash-joins", False)
    calls = {k: r for k, r in data.items() if list(alternatives(layout(r[2])))}
    for fold in range(5):
        yield fold, {k: r for k, r in calls.items() if int(r[0].split("-")[0])%5 == fold}
    yield -1, records(WORK/"dash-joins", True)


def run(root, register):
    data = trial.load(root)
    x = torch.load(register/"features.pt", weights_only=True).cuda()[:, :791]
    rows = json.loads((register/"data.json").read_bytes())
    y, _ = targets(rows, x.device)
    folds = torch.tensor([int(r["name"].split("-")[0])%5 for r in rows], device=x.device)
    for fold, panel in panels():
        out = root/f"fold{fold}"
        out.mkdir()
        state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
        silence = state["vocab"]["#"]
        if fold >= 0:
            states = [fit(x, y, folds == fold, 48, None, s, x[:0], 40) for s in SEEDS]
            config = dict(inputs=791, states=states, silence=silence, centres=None)
            state["style"] = dict(modes=config)
            state["relative"]["modes"] = config
        freeze(state, panel, out/"direct")
        for name, weight in (("shape", 0.), ("span", .3)):
            args = dict(semantic=True, depth=2, width=64)
            trained = [trial.fit(data, fold, args, weight, seed, 300) for seed in trial.SEEDS]
            state["inflection"] = dict(args=args, states=trained, silence=silence, quotes=fold < 0)
            freeze(state, panel, out/name)
            if fold in (2, -1):
                torch.save(state, out/name/"attention.pt")
        print("frozen", fold, len(panel), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("register", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.register)
