# SPDX-License-Identifier: GPL-3.0-only
"""Measure predictability of substantial pauses inside unpunctuated clauses."""

import argparse
import json
from functools import lru_cache
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from bank import SILENCE
from control_clause import MARKS
from control_data import check
from control_net import VALID
from phrase_break import features, lexical


def describe(words, i, mark, previous):
    values = features(words, i)
    values.extend(float(m == v) for v in (mark, previous) for m in MARKS)
    for j in (0, i-3, i+2, len(words)-1):
        values.extend(lexical(words[j] if 0 <= j < len(words) else ""))
    return values


def syntax(doc, i):
    """Describe dependencies around a word boundary, without splitting aligned tokens."""
    values = []
    for token in doc[i-2:i+2]:
        values.extend(float(token.pos_ == pos) for pos in
                      "ADJ ADV ADP AUX CCONJ DET NOUN PRON PROPN PART SCONJ VERB".split())
        values.extend(float(token.dep_ == dep) for dep in
                      "ROOT nsubj dobj pobj prep conj cc advcl relcl mark aux ccomp".split())
        values.extend([token.head.i < i, token.left_edge.i == i, token.right_edge.i == i-1,
                       min(10, abs(token.head.i-token.i))/10])
    crossing = [t for t in doc if (t.i < i) != (t.head.i < i)]
    values.extend([len(crossing)/4, len(crossing) == 1,
                   max((abs(t.i-t.head.i) for t in crossing), default=0)/10,
                   any(t.dep_ in ("nsubj", "nsubjpass") and t.right_edge.i == i-1 for t in doc),
                   any(t.left_edge.i == i and t.dep_ in ("relcl", "advcl", "conj") for t in doc)])
    return values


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


@lru_cache(maxsize=1)
def parser():
    try:
        import en_core_web_sm
    except ImportError as error:
        raise ValueError("Syntax playback needs en_core_web_sm. See docs/neural-breaks.md") from error
    return en_core_web_sm.load(disable=["ner", "lemmatizer"])


def parse(rows):
    nlp = parser()
    from spacy.tokens import Doc
    docs = ((Doc(nlp.vocab, words=row[1]), row) for row in rows)
    yield from nlp.pipe(docs, as_tuples=True, batch_size=128)


def examples(work, use_syntax=False):
    rows = units(work)
    records = parse(rows) if use_syntax else ((None, row) for row in rows)
    for doc, (held, words, mark, previous, gaps) in records:
        for i, gap in enumerate(gaps, 2):
            values = describe(words, i, mark, previous)
            if doc is not None:
                values.extend(syntax(doc, i))
            yield held, values, gap


def network(width):
    return nn.Sequential(nn.Linear(width, 96), nn.SiLU(), nn.Dropout(.2),
                         nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, 1))


@torch.inference_mode()
def predict_breaks(text, weights, threshold=.6):
    from control_clause import clauses
    rows = []
    previous, offset = "", 0
    for words, mark in clauses(text, complete=True):
        if len(words) >= 4:
            rows.append((offset, words, mark, previous))
        offset += len(words)
        previous = mark
    if not rows:
        return {}
    values, indexes = [], []
    for doc, (offset, words, mark, previous) in parse(rows):
        for i in range(2, len(words)-1):
            values.append(describe(words, i, mark, previous)+syntax(doc, i))
            indexes.append((offset, i))
    x = torch.tensor(values, dtype=torch.float32)
    scores = []
    for state in weights:
        model = network(x.size(1))
        model.load_state_dict(state)
        scores.append(model.eval()(x).sigmoid())
    scores = torch.stack(scores).mean(0).flatten().tolist()
    best = {}
    for (offset, i), score in zip(indexes, scores, strict=True):
        if score >= threshold and score > best.get(offset, (-1, 0))[0]:
            best[offset] = (score, i)
    return {offset+i:score for offset, (score, i) in best.items()}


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
