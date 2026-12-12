# SPDX-License-Identifier: GPL-3.0-only
"""Decode text-predicted pitch through a separately selected acoustic checkpoint."""

import argparse
from pathlib import Path

import torch
from torch import nn

from reading_net import Melody


def predictor(state):
    return Melody(len(state["vocab"])+1, state["width"], state["attention"],
                  state.get("stress", False), state.get("phrase", False))


def attach(net, state):
    net.pitch_sources = nn.ModuleList()
    for source in state["pitch_sources"]:
        model = predictor(dict(state, **source))
        model.load_state_dict(source["weights"])
        net.pitch_sources.append(model)
    net.pitch_gain = state["pitch_gain"]


def combine(base, sources, gain=1.):
    if not sources or not 0 < gain <= 2:
        raise ValueError("Expected pitch models and a positive gain up to two")
    result = dict(base, pitch_sources=[], pitch_gain=gain)
    for source in sources:
        if source["kind"] != "reading" or base["kind"] != "reading":
            raise ValueError("Expected acoustic models")
        for key in ("vocab", "clauses", "stress"):
            if base.get(key, False) != source.get(key, False):
                raise ValueError(f"Incompatible {key}")
        keys = predictor(source).state_dict()
        result["pitch_sources"].append(dict(width=source["width"], attention=source["attention"],
                                            phrase=source.get("phrase", False),
                                            weights={k:source["net"][k] for k in keys}))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("base", type=Path)
    cli.add_argument("sources", nargs="+", type=Path)
    cli.add_argument("--gain", type=float, default=1.)
    args = cli.parse_args()
    base, *sources = [torch.load(path, weights_only=True, map_location="cpu")
                      for path in (args.base, *args.sources)]
    state = combine(base, sources, args.gain)
    args.output.mkdir()
    torch.save(state, args.output/("attention.pt" if base["attention"] else "local.pt"))
