#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze counterfactual style predictions on inner inventory chapters."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.register_trials import SEEDS, targets, cluster, fit
from experiments.neural.register_data import WORK
from experiments.neural.style_data import records, freeze
from inference.models.reading_modes import alternatives, layout


def subset(fold=2):
    return {k: r for k, r in records(WORK/"dash-joins", False).items()
            if int(r[0].split("-")[0])%5 == fold and list(alternatives(layout(r[2])))}


def render(root):
    x = torch.load(root/"features.pt", weights_only=True).cuda()
    y, held = targets(json.loads((root/"data.json").read_bytes()), x.device)
    centres = cluster(y[~held].clamp(-3, 3), 6)
    data = subset()
    print("inner passages", list(data), flush=True)
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    freeze(state, data, root/"inverted")
    for name, c, steps in (("direct", None, 40), ("groups", centres, 100)):
        inputs = 791
        states = [fit(x[:, :inputs], y, held, 48, c, s, x[:0], steps) for s in SEEDS]
        config = dict(inputs=inputs, states=states, silence=state["vocab"]["#"],
                      centres=c.cpu() if c is not None else None)
        state["style"] = dict(modes=config)
        state["relative"]["modes"] = config
        freeze(state, data, root/name)
        torch.save(state, root/name/"attention.pt")
        if name == "direct":
            config["pitch_gain"] = 2.5
            (root/"boost").mkdir()
            torch.save(state, root/"boost/attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    torch.set_num_threads(1)
    render(cli.parse_args().root)
