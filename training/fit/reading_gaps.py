# SPDX-License-Identifier: GPL-3.0-only
"""Training entry points for the gaps model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from inference.frontend.text import WORD
from training.corpus.alignment_io import read_tier
from inference.frontend.clauses import clauses, MARKS
from training.corpus.control_data import check
from training.corpus.splits import VALID
from inference.models.reading_gaps import boundaries, network, median, BINS, STEP_MS


def collect(root, contextual=False, sentence=False, annotate=None):
    records = []
    for clip in json.loads((root/"clips.json").read_bytes()):
        check(clip)
        text = clip["text"]
        aligned = [(a,b,w) for a,b,w in read_tier(root/"textgrids"/(clip["id"]+".TextGrid"), "words")
                   if WORD.fullmatch(w)]
        if [w for a,b,w in aligned] != [w for words,_ in clauses(text, complete=True) for w in words]:
            continue
        parts = list(clauses(text, complete=True)) if contextual or sentence else None
        for j, (i, mark, x) in enumerate(boundaries(text)):
            gap = round(1000*(aligned[i][0]-aligned[i-1][1]))
            if 0 <= gap <= 3500:
                row = (clip["track"], mark, x, gap)
                if annotate is not None:
                    row += (annotate(clip["id"], aligned[i-1], aligned[i]),)
                if sentence:
                    from inference.models.reading_punctuation import sentence_pair
                    records.append((*row, sentence_pair(parts, j)))
                else:
                    records.append((*row, parts[j:j+2]) if contextual else row)
    return records


def fit(rows, seed):
    tracks, marks, inputs, times = map(np.asarray, zip(*rows))
    held = np.isin(tracks, list(VALID))
    torch.manual_seed(seed)
    x = torch.tensor(inputs[~held], device="cuda", dtype=torch.float32)
    y = torch.tensor(np.rint(times[~held]/STEP_MS).clip(0, BINS-1), device="cuda", dtype=torch.long)
    net = network(x.size(1)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.05)
    cdf = (torch.arange(BINS-1, device="cuda") >= y[:, None]).float()
    for _ in range(24):
        for ids in torch.randperm(len(x), device="cuda").split(512):
            logits = net(x[ids])
            delta = logits.softmax(-1).cumsum(-1)[:, :-1]-cdf[ids]
            loss = delta.square().sum(1).mean()+.2*nn.functional.cross_entropy(logits, y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    net = net.cpu().eval()
    with torch.no_grad():
        estimate = median(net(torch.tensor(inputs[held], dtype=torch.float32)).softmax(-1)).numpy()
    for mark in MARKS:
        true = times[held & (marks == mark)]
        if len(true):
            pred = estimate[marks[held] == mark]
            prior = np.median(times[~held & (marks == mark)])
            print(mark, len(true), "MAE constant/model", round(abs(prior-true).mean(), 1),
                  round(abs(pred-true).mean(), 1))
    return net.state_dict()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("corpus", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--marks", default=",", help="Punctuation controlled by the secondary network")
    cli.add_argument("--seed", type=int, default=320)
    args = cli.parse_args()
    state = torch.load(args.model, map_location="cpu", weights_only=True)
    if state["kind"] != "reading":
        cli.error("Expected a neural acoustic model")
    if not args.marks or set(args.marks)-set(MARKS):
        cli.error("Unknown punctuation")
    state["gap_marks"] = args.marks
    state["gap_seed"] = args.seed
    rows = collect(args.corpus)
    print(len(rows), "punctuation boundaries")
    state["gaps"] = fit(rows, args.seed)
    args.output.mkdir()
    torch.save(state, args.output/"attention.pt")
