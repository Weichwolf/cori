#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Check the selected ensembles on reserved inventory chapters without refitting."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.join_trials import Joins, split, corrected, metrics
from inference.models.reading_joins import Connection, connected


@torch.inference_mode()
def audit(cache, models):
    data = torch.load(cache, map_location="cpu", weights_only=True)
    keep = torch.tensor([split(name) == 2 for name in data["clips"]])
    x, base, phones, links = [data[k][keep].cuda() for k in ("x", "clock", "phones", "links")]
    if (data["links"] & (keep != keep.roll(1))).any():
        raise ValueError("Broken shared word")
    results = {"parent": base}
    for folder in models:
        cfg = torch.load(folder/"attention.pt", map_location="cpu", weights_only=True)["joins"]
        model = Connection if "threshold" in cfg else Joins
        net = model(cfg["size"]).eval().cuda()
        outputs = []
        for state in cfg["states"]:
            net.load_state_dict(state)
            outputs.append(net(x, base, phones))
        pred = torch.stack(outputs).mean(0)
        if "threshold" in cfg:
            results[str(folder)] = connected(pred, base, phones, links, cfg["mode"], cfg["threshold"])
            continue
        results[str(folder)] = corrected(pred, base, phones, links, cfg["mode"])
    target = data["target"][keep].cuda()
    adjacent = links | links.roll(-1)
    print(len(base), int(adjacent.sum()), int((target[:, 1] < 50).sum()))
    zero = target[:, 1] == 0
    long = target[:, 1] >= 250
    print("zero and long", int(zero.sum()), int(long.sum()))
    for name, y in results.items():
        print(name, metrics(y, target).cpu().numpy().round(2),
              "hits", int(((y[:, 1] == 0) & zero).sum()),
              "false", int(((y[:, 1] < 50) & long).sum()),
              "adjacent", round(float((y-target).sum(1)[adjacent].abs().mean()), 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("models", type=Path, nargs="+")
    args = cli.parse_args()
    torch.set_num_threads(1)
    audit(args.cache, args.models)
