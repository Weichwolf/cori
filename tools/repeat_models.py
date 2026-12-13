#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Evaluate strength and spectral shaping on an unchanged text-clock checkpoint."""

import argparse
from pathlib import Path

import torch


def prepare(source, output):
    state = torch.load(source/"attention.pt", map_location="cpu", weights_only=True)
    config = state["acoustic"]
    if config["clock"] != "text" or config.get("shape") or config.get("releases"):
        raise ValueError("Expected the unmodified Text head")
    for mode in ("text", "half", "envelope", "protected"):
        folder = output/str(config["seed"])/mode
        folder.mkdir(parents=True)
        updated = dict(config, clock=mode, shape=None if mode == "text" else mode)
        torch.save(dict(state, acoustic=updated), folder/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    prepare(args.source, args.output)
