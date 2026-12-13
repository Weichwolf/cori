#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Learn sentence gaps from paragraph layout and the adjacent complete clauses."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.transition_playback import WORK, VALID, check, passages
from training.corpus.alignment_io import read_tier
from inference.frontend.text import WORD
from inference.frontend.clauses import clauses
from inference.models.reading_paragraphs import offsets


def examples(work, held):
    root = work/"four-books"
    units = json.loads((work/"clause-units.json").read_bytes())
    for row in json.loads((root/"clips.json").read_bytes()):
        check(row)
        name, text = row["id"], row["text"]
        if (row["track"] in VALID) != held or name not in units:
            continue
        parts = list(clauses(text, complete=True))
        starts = offsets(text)
        tokens = [w for words, _ in parts for w in words]
        aligned = [(a,b,w) for a,b,w in read_tier(root/"textgrids"/(name+".TextGrid"), "words")
                   if WORD.fullmatch(w)]
        if tokens != [w for a,b,w in aligned]:
            continue
        cursor = pos = 0
        for passage in passages(units[name]):
            group = []
            for _, _, _, _, words, mark, _ in passage:
                while parts[cursor] != (words, mark):
                    pos += len(parts[cursor][0])
                    cursor += 1
                pos += len(words)
                cursor += 1
                group.append((words, mark, pos))
            for (left, mark, k), (right, end, _) in zip(group, group[1:]):
                if mark not in ".!?":
                    continue
                gap = round(1000*(aligned[k][0]-aligned[k-1][1]))
                if 0 <= gap <= 3500:
                    yield name, left, mark, right, end, k in starts, gap


def screen(data, output, first_seed):
    import hashlib
    import time
    from inference.models.reading_paragraphs import cues, network
    from torch.nn.functional import smooth_l1_loss
    held = torch.tensor([hashlib.sha256(name.encode()).digest()[0] < 51 for name, *_ in data], device="cuda")
    x = torch.tensor([cues(*row[1:-1]) for row in data], device="cuda", dtype=torch.float32)
    y = torch.tensor([row[-1]/1000 for row in data], device="cuda")
    para = x[:, 0] > 0
    test = held & para
    def report(label, values):
        err = (values-y[test]).abs()*1000
        print(label, len(err), float(err.mean()), float(err.quantile(.9)))
    report("pooled", y[~held & para].median())
    report("by mark", torch.stack([y[~held & para & (x[:, j]>0)].median() for j in range(1,4)])[x[test,1:4].argmax(1)])
    state = torch.load(WORK/"relative/selected/attention.pt", weights_only=True, map_location="cpu")
    def save(name, config):
        folder = output/name
        folder.mkdir(parents=True)
        torch.save(dict(state, paragraphs=config), folder/"attention.pt")
    save("pooled", dict(median=float(y[para].median()*1000)))
    for width in (4, 32):
        start = time.monotonic()
        for full in (False, True):
            states, curves = [], []
            train = ~held if not full else torch.ones_like(held)
            for seed in range(first_seed, first_seed+4):
                torch.manual_seed(seed)
                model = network(width).cuda()
                opt = torch.optim.AdamW(model.parameters(), lr=.02)
                history = []
                for step in range(201):
                    pred = model(x).flatten()
                    if step in (25, 50, 100, 200):
                        history.append(pred[test].detach().clamp(.7, 2.))
                    if step == 200:
                        break
                    loss = smooth_l1_loss(pred[train], y[train], beta=.15)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                curves.append(torch.stack(history))
                states.append(model.cpu().state_dict())
            if not full:
                for j, pred in enumerate(torch.stack(curves).mean(0)):
                    report((width, 25*2**j), pred)
        save(str(width), dict(states=states, width=width))
        print("seconds, peak MiB", time.monotonic()-start, torch.cuda.max_memory_allocated()/2**20)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--first-seed", type=int, default=475)
    args = cli.parse_args()
    data = list(examples(WORK/"dash-joins", False))
    for mark in ".!?":
        for para in (False, True):
            x = [r[-1] for r in data if r[2] == mark and r[5] == para]
            print(mark, para, len(x), np.percentile(x, [10, 25, 50, 75, 90]))
    screen(data, args.output, args.first_seed)
