#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Build paired comma examples from the same clock as the single-join study."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.history_data import split
from inference.models.reading_asides import windows, sharing


def prepare(folder, path, output):
    data = torch.load(path, weights_only=True, map_location="cpu")
    names, features, base, targets, phones, keys = [], [], [], [], [], []
    cursor = offset = 0
    for shard in range(2):
        for name, parts, rows in torch.load(folder/f"data-{shard}.pt", weights_only=True, map_location="cpu"):
            split(name)
            commas = {}
            i = 0
            for j, (words, mark) in enumerate(parts[:-1]):
                i += len(words)
                if mark == ",":
                    if (name != data["clips"][cursor] or
                            not torch.equal(data["clock"][cursor, ::2], rows[i-1:i+1, 0]) or
                            not torch.equal(data["target"][cursor, ::2], rows[i-1:i+1, 5])):
                        raise ValueError("Comma cache mismatch")
                    commas[j] = cursor
                    cursor += 1
            for left, right, ids in windows(parts):
                names.append(name)
                pair = [commas[left], commas[right]]
                features.append(data["x"][pair])
                ids = torch.tensor(ids)
                words = rows[ids.clamp_min(0)//2]
                gap = ids%2 == 1
                valid = ids >= 0
                for field, column, dest in (("clock", 0, base), ("target", 5, targets)):
                    values = words[:, column]*valid
                    values[[1, 6]] = data[field][pair, 1]
                    dest.append(values)
                phones.append(torch.where(gap, -1., words[:, 10])*valid)
                keys.append(torch.where(valid, ids+offset, -1).tolist())
            offset += len(rows)*2
    if cursor != len(data["clips"]):
        raise ValueError("Unused commas")
    slots = sharing(keys)
    result = dict(names=names, x=torch.stack(features), base=torch.stack(base), target=torch.stack(targets),
                  phones=torch.stack(phones), slots=slots)
    print("windows", len(names), "split", torch.tensor([split(n) for n in names]).bincount(),
          "overlapping", int((slots[..., 1] >= 0).any(1).sum()))
    print("missing", int(((result["target"] == 0) & (result["phones"] > 0)).sum()))
    torch.save(result, output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    prepare(args.folder, args.cache, args.output)
