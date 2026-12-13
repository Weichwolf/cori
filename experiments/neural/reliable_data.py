#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Cache the unmodified sentence pitch experiment for matched comparisons."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.fit.sentence_pitch import WORK, examples, features, indices


def cache(path):
    state = torch.load(WORK/"contrast/masked/attention.pt", map_location="cpu", weights_only=True)
    parts, rows = examples(state)
    train, held = indices(parts, "cpu")
    print(train.shape, held.shape, rows.shape, flush=True)
    x = features(parts, rows)[0]
    torch.save((x.cpu(), rows, train, held), path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    torch.set_num_threads(1)
    cache(cli.parse_args().output)
