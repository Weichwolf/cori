#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze inventory passage controls before accessing acoustic targets."""

import argparse
import hashlib
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.history_data import split
from experiments.neural.rhythm_data import WORK, records, frame_inputs, load_network, read_lexicon, word_clock


def panel():
    groups = [[], []]
    for name, group, text, flags in records(WORK/"dash-joins", training=True, transitions=True):
        part = split(name)
        if part == 2:
            continue
        key = f"{name}-{group[0][0]}"
        groups[part].append((key, name, group, text, len(flags)))
    for rows, size in zip(groups, [512, 128]):
        yield from sorted(rows, key=lambda r: hashlib.sha256(r[0].encode()).digest())[:size]


@torch.inference_mode()
def freeze(output, index, shards):
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    net = load_network(state)
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    saved = []
    for key, name, group, text, count in list(panel())[index::shards]:
        x = frame_inputs(net, text, lex, state)[0]
        if word_clock(x.numpy())[-1]+1 != count:
            raise ValueError(f"Word mismatch in {key}")
        saved.append((key, name, group, x))
        if len(saved)%32 == 0:
            print(index, len(saved), flush=True)
    torch.save(saved, output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("index", type=int)
    cli.add_argument("--shards", type=int, default=3)
    args = cli.parse_args()
    torch.set_num_threads(1)
    freeze(args.output, args.index, args.shards)
