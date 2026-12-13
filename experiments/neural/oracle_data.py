#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze a small inventory-only baseline for oracle ablations."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.cadence_data import sample, WORK, freeze
from experiments.neural.transition_playback import VALID


def panel():
    rows = dict(list(sample(True).items())[:64])
    if any(int(name.split("-")[0]) in VALID for name, *_ in rows.values()):
        raise ValueError("Training passages only")
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    torch.set_num_threads(1)
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    freeze(state, panel(), cli.parse_args().folder/"base")
