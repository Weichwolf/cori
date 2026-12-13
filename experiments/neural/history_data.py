#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Reserve distinct chapters and repeated three-word spans before passage training."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.rhythm_data import training
from inference.models.reading_prominence import inputs


def split(name):
    training(name)
    return {2: 2, 3: 1}.get(int(name.split("-")[0]) % 5, 0)


def pairs(items):
    groups = [defaultdict(dict) for _ in range(3)]
    for i, (name, parts, _) in enumerate(items):
        group = groups[split(name)]
        offset = 0
        for words, _ in parts:
            for j in range(len(words)-2):
                group[tuple(words[j:j+3])].setdefault(name, (i, offset+j))
            offset += len(words)
    seen = set()
    panels = []
    for group in groups:
        selected = []
        for phrase, records in sorted(group.items()):
            if phrase not in seen and len(records) >= 2:
                selected.append(list(records.values())[:2])
        panels.append(selected)
        seen.update(group)
    return panels


def inventory(folder):
    items = []
    for f in ("data-0.pt", "data-1.pt", "singles.pt"):
        items.extend(torch.load(folder/f, map_location="cpu", weights_only=True))
    return sorted(items, key=lambda r: r[0])


def prepare(folder, path):
    items = inventory(folder)
    panels = pairs(items)
    parts, values, passages, clause_ids, words = [], [], [], [], []
    for i, (name, group, rows) in enumerate(items):
        prev = ""
        ids = []
        if len(rows) != sum(len(w) for w, _ in group):
            raise ValueError("Word clock mismatch")
        for j, (tokens, mark) in enumerate(group):
            ids.append(len(parts))
            parts.append((tokens, mark, prev))
            prev = mark
            clause_ids.extend([j]*len(tokens))
        passages.append(torch.tensor(ids))
        words.append(torch.arange(len(rows))+len(clause_ids)-len(rows))
        values.append(rows if split(name) != 2 else torch.cat((rows[:, :5], torch.zeros_like(rows[:, 5:])), 1))
    pad = torch.nn.utils.rnn.pad_sequence
    data = dict(names=[name for name, _, _ in items], rows=torch.cat(values),
                parts=parts, groups=pad(passages, True, -1),
                words=pad(words, True, -1), clauses=torch.tensor(clause_ids),
                split=torch.tensor([split(n) for n, _, _ in items]),
                pairs=[torch.tensor(p) for p in panels])
    print("passages", data["split"].bincount(), "trigrams", list(map(len, panels)), flush=True)
    print("words", len(data["rows"]), "clauses", len(parts), flush=True)
    embeddings, cursor = [], 0
    for i in range(0, len(parts), 128):
        batch = parts[i:i+128]
        size = sum(len(words) for words, _, _ in batch)
        embeddings.append(inputs(batch, data["rows"][cursor:cursor+size, 0].cuda(), True).cpu())
        cursor += size
    data["x"] = torch.cat(embeddings)
    torch.save(data, path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    prepare(args.folder, args.output)
