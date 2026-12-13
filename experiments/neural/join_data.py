#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Pair precomputed speech clocks with printed commas and aligned gap lengths."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.rhythm_data import training, WORK, records
from experiments.neural.pace_score import pauses
from inference.models.reading_punctuation import boundaries, features, sentence_pair
from inference.models.reading_joins import baseline, HOP


@torch.inference_mode()
def prepare(folder, path):
    passages = list(records(WORK/"dash-joins", training=True, transitions=True))
    raw, pairs, predicted, targets, clips, links = [], [], [], [], [], []
    for shard in range(2):
        cache = torch.load(folder/f"data-{shard}.pt", weights_only=True, map_location="cpu")
        for record, stored in zip(passages[shard::2], cache, strict=True):
            name, group, text, _ = record
            training(name)
            parts = [(r[4], r[5]) for r in group]
            if (name, parts) != stored[:2]:
                raise ValueError("Clock cache mismatch")
            rows = stored[2]
            previous = None
            for j, ((i, mark, values), gap) in enumerate(zip(boundaries(text), pauses(name, group), strict=True)):
                if mark != gap["mark"] or parts[j][0][-1] != gap["word"]:
                    raise ValueError("Boundary mismatch")
                if mark != ",":
                    continue
                clips.append(name)
                raw.append(values)
                pairs.append(sentence_pair(parts, j))
                predicted.append([rows[i-1, 0], rows[i, 0], rows[i-1, 10], rows[i, 10]])
                targets.append([rows[i-1, 5], gap["actual"], rows[i, 5]])
                links.append(previous == i-1)
                previous = i
    print(len(raw), "commas", sum(links), "shared words", flush=True)
    config = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")["gaps"]
    x = features(raw, pairs, "cuda").cpu()
    p = torch.tensor(predicted)
    gap = (baseline(x, config)/HOP).round()*HOP
    clock = torch.stack((p[:, 0], gap, p[:, 1]), 1)
    torch.save(dict(x=x, clock=clock, phones=p[:, 2:], target=torch.tensor(targets),
                    clips=clips, links=torch.tensor(links)), path)
    print(x.shape, "baseline MAE", (torch.tensor(targets)-clock).abs().mean(0))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    prepare(args.folder, args.output)
