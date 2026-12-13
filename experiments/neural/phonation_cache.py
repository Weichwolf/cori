#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Cache frozen neural predictions on training clocks for phonation diagnostics."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.voice_colour import WORK, prepare
from inference.frontend.lexical_stress import load


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    state = torch.load(WORK/"paragraph/32/attention.pt", weights_only=True, map_location="cpu")
    rows, labels, strength, mel = torch.load(args.data, weights_only=True)
    pred, target, train, _, pitch, _ = prepare(WORK/"dash-joins", state, load(WORK/"hard20/stress.dict"), pitch=True)
    spans = torch.cat(list(train.values()))
    spans = spans[spans[:,0].argsort()]
    start, size = spans.unbind(1)
    if size.tolist() != [r[-1] for r in rows]:
        raise ValueError("Training clocks differ")
    index = torch.arange(len(mel), device="cuda")+torch.repeat_interleave(start-size.cumsum(0)+size, size)
    if not torch.equal(mel, target[index].cpu()):
        raise ValueError("Training spectra differ")
    torch.save((pred[index].cpu(), pitch[index].cpu()), args.output)
