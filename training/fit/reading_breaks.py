# SPDX-License-Identifier: GPL-3.0-only
"""Training entry points for the breaks model."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from inference.frontend.text import SILENCE
from training.corpus.control_data import check
from training.corpus.splits import VALID
from inference.models.reading_breaks import describe, syntax, parse, network


def units(work):
    for name, spans in json.loads((work/"clause-units.json").read_bytes()).items():
        track = int(name.split("-")[0])
        check(dict(id=name, track=track, role="inventory"))
        with np.load(work/"control-all"/(name+".npz")) as row:
            labels, onset = row["labels"].tolist(), row["onset"]
            length = np.bincount(row["idx"], minlength=len(labels))
        for _, _, start, end, words, mark, previous in spans:
            starts = np.flatnonzero(onset[start:end])+start
            if len(starts) != len(words):
                raise ValueError("Missing word alignment")
            if len(words) >= 4:
                yield track in VALID, words, mark, previous, [
                    int(length[j])*10 if labels[j] == SILENCE else 0 for j in starts[2:-1]-1]


def examples(work, use_syntax=False):
    rows = units(work)
    records = parse(rows) if use_syntax else ((None, row) for row in rows)
    for doc, (held, words, mark, previous, gaps) in records:
        for i, gap in enumerate(gaps, 2):
            values = describe(words, i, mark, previous)
            if doc is not None:
                values.extend(syntax(doc, i))
            yield held, values, gap


def fit(x, y, seed):
    torch.manual_seed(seed)
    model = network(x.size(1)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    for _ in range(12):
        for batch in torch.randperm(len(x), device=x.device).split(1024):
            scores = model(x[batch]).squeeze(1)
            loss = nn.functional.binary_cross_entropy_with_logits(scores, y[batch])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--syntax", action="store_true")
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--threshold", type=float, default=.6)
    cli.add_argument("--seconds", type=float, default=.21)
    args = cli.parse_args()
    if not (0 < args.threshold <= 1 and .04 <= args.seconds <= 1):
        cli.error("Expected threshold in (0,1] and break duration in [0.04,1] seconds")
    if args.checkpoint and not args.syntax:
        cli.error("Playback requires the syntax model")
    args.output.mkdir()
    held, data, gap = map(np.asarray, zip(*examples(args.work, args.syntax)))
    print("training/held, >=120 ms", [(len(v), int((v>=120).sum())) for v in (gap[~held], gap[held])], flush=True)
    x = torch.tensor(data, dtype=torch.float32, device="cuda")
    y = torch.tensor(gap>=120, dtype=torch.float32, device="cuda")
    train, test = x[~held], x[held]
    train_y = y[~held]
    outputs, weights = [], []
    for seed in (322, 323):
        start = time.monotonic()
        model = fit(train, train_y, seed)
        outputs.append(model(test).detach().sigmoid().flatten().cpu().numpy())
        print(seed, time.monotonic()-start, flush=True)
        weights.append(model.cpu().state_dict())
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if state["kind"] != "reading" or not state.get("clauses"):
            cli.error("Expected a clause reading checkpoint")
        state.update(breaks=weights, break_threshold=args.threshold, break_seconds=args.seconds)
        torch.save(state, args.output/("attention.pt" if state["attention"] else "local.pt"))
    score = np.mean(outputs, axis=0)
    true = gap[held]
    for threshold in (.05, .1, .15, .2, .25, .3, .4, .5, .6):
        selected = true[score >= threshold]
        print(threshold, len(selected), int((selected>=120).sum()), int((selected==0).sum()),
              "median ms", np.median(selected) if len(selected) else None)
