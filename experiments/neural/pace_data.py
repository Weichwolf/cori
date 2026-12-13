#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze the current text-only phone clock for complete inventory clauses."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.fit.segment_trials import WORK, prepare


def collect():
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    # The new timing stage precedes cadence and sentence pitch.
    state.pop("prominence")
    state.pop("cadence")
    return prepare(state)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.save(collect(), args.output)
