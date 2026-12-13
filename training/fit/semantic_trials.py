#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare lexical and BERT pause classifiers with optional pitch supervision."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK
from inference.frontend.text import SILENCE
from training.corpus.control_data import check
from training.corpus.splits import VALID
from inference.models.reading_boundaries import LEVELS, network
from training.fit.reading_boundaries import report, timing
from inference.models.reading_breaks import describe
from inference.models.reading_semantics import vectors


def labels(f0, frames, phones, starts, end):
    """Gap duration and median voiced pitch on either side of the boundary."""
    edges = np.searchsorted(frames, [*starts, end])
    medians = []
    for a, b in zip(edges, edges[1:]):
        voiced = f0[a:b]
        voiced = voiced[voiced > 0]
        medians.append(float(np.median(voiced)) if len(voiced) >= 3 else 0.)
    for i in range(2, len(starts)-1):
        k = starts[i]-1
        gap = edges[i]-np.searchsorted(frames, k) if phones[k] == SILENCE else 0
        yield gap*10, medians[i-1], medians[i]


def collect(work):
    rows = []
    for name, spans in json.loads((work/"clause-units.json").read_bytes()).items():
        track = int(name.split("-")[0])
        check(dict(id=name, track=track, role="inventory"))
        with np.load(work/"control-all"/(name+".npz")) as data:
            phones, onset, frames, hz = data["labels"].tolist(), data["onset"], data["idx"], data["f0"]
        for _, _, a, b, words, mark, previous in spans:
            if len(words) < 4:
                continue
            starts = np.flatnonzero(onset[a:b])+a
            if len(starts) != len(words):
                raise ValueError("Bad alignment")
            rows.append((words, mark, previous, list(labels(hz, frames, phones, starts, b)), track in VALID))
    x, y, groups, held, embeddings = [], [], [], [], []
    for j in range(0, len(rows), 128):
        batch = rows[j:j+128]
        embeddings.append(vectors([(r[0], r[1]) for r in batch], "cuda").cpu())
        for k, (words, mark, previous, outcomes, valid) in enumerate(batch, j):
            x.extend(describe(words, i, mark, previous) for i in range(2, len(words)-1))
            y.extend(outcomes)
            groups.extend([k]*len(outcomes))
            held.extend([valid]*len(outcomes))
    return torch.tensor(x, dtype=torch.float32), torch.cat(embeddings), torch.tensor(y), torch.tensor(groups), torch.tensor(held)


def fit(x, y, test, seed, joint):
    torch.manual_seed(seed)
    net = network(x.shape[1], len(LEVELS)+(2 if joint else 0)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.002, fused=True)
    gaps = (y[:, :1] >= y.new_tensor(LEVELS)).float()
    hz = y[:, 1:]
    pitch = (hz.clamp_min(1)/194).log()*5
    checkpoints, scores = [], []
    for epoch in range(1, 13):
        net.train()
        for ids in torch.randperm(len(y), device="cuda").split(1024):
            z = net(x[ids])
            loss = F.binary_cross_entropy_with_logits(z[:, :7], gaps[ids])
            if joint:
                error = (z[:, 7:]-pitch[ids]).abs()
                loss = loss+.05*(error*(hz[ids] > 0)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch in (4, 8, 12):
            with torch.no_grad():
                scores.append(net.eval()(test)[:, :7].sigmoid().cpu())
                checkpoints.append({k: v.cpu() for k, v in net.state_dict().items()})
    return checkpoints, torch.stack(scores)


def train(data, output, state, seeds):
    raw, embedding, y, groups, held = data
    gaps = y[held, 0]
    print("training / held boundaries", len(y)-len(gaps), len(gaps), int((gaps >= 120).sum()), flush=True)
    for name, contextual, joint in [("lexical", False, False), ("semantic", True, False),
                                    ("joint", True, True)]:
        x = torch.cat([raw, .25*embedding], 1) if contextual else raw
        a, b, c = x[~held].cuda(), y[~held].cuda(), x[held].cuda()
        models, curves = zip(*(fit(a, b, c, seed, joint) for seed in seeds))
        for j, scores in enumerate(torch.stack(curves).mean(0)):
            label = name+str(4*(j+1))
            print(label, flush=True)
            report(scores[:, 2], gaps, groups[held])
            timing(scores, gaps, groups[held])
            bundle = dict(semantic=contextual, joint=joint, levels=LEVELS, seeds=seeds,
                          states=[checkpoints[j] for checkpoints in models])
            folder = output/label
            folder.mkdir()
            torch.save(dict(state, boundaries=bundle), folder/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=[350, 351, 352, 353])
    args = cli.parse_args()
    args.output.mkdir()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    train(collect(WORK), args.output, state, args.seeds)
