#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare fixed, vowel-conditioned and learned readings of frequent function words."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK, read_lexicon
from inference.frontend.text import SILENCE
from training.corpus.control_data import check
from training.corpus.splits import VALID
from inference.models.reading_forms import FORMS, features, model


def examples(lex, vocab):
    rows = defaultdict(list)
    for name, spans in json.loads((WORK/"clause-units.json").read_bytes()).items():
        track = int(name.split("-")[0])
        check(dict(id=name, track=track, role="inventory"))
        with np.load(WORK/"control-all"/(name+".npz")) as row:
            labels, onset = row["labels"].tolist(), row["onset"]
        for _, _, i, j, words, *_ in spans:
            starts = np.flatnonzero(onset[i:j])+i
            for k, (word, a, b) in enumerate(zip(words, starts, [*starts[1:], j], strict=True)):
                if word in FORMS:
                    phones = tuple(p for p in labels[a:b] if p != SILENCE)
                    if phones in FORMS[word]:
                        rows[word, track in VALID].append(
                            (features(words, k, lex, vocab), FORMS[word].index(phones)))
    return rows


def fit(rows, word):
    def batch(held):
        x, y = zip(*rows[word, held])
        return torch.tensor(x, device="cuda"), torch.tensor(y, device="cuda")
    x, y = batch(False)
    test, target = batch(True)
    print(word, len(y), len(target), "fixed, majority, vowel hits",
          int((target == 0).sum()), int((target == y.mode().values).sum()),
          int((test[:, 0] == target).sum()) if word != "and" else "-")
    weights, scores = [], []
    for seed in (18, 29, 40, 51):
        torch.manual_seed(seed)
        net = model(x.size(1), len(FORMS[word])).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=.025)
        curve = []
        for step in range(1, 101):
            loss = torch.nn.functional.cross_entropy(net(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step in (10, 25, 50, 100):
                with torch.no_grad():
                    z = net(test)
                    curve.append((round(float(torch.nn.functional.cross_entropy(z, target)), 3),
                                  int((z.argmax(1) == target).sum())))
            if step == 50:
                scores.append(net(test).detach().softmax(1))
                weights.append({k: v.cpu() for k, v in net.state_dict().items()})
        print(seed, curve)
    print("ensemble", int((sum(scores).argmax(1) == target).sum()), flush=True)
    return weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    lex.update(state["pronunciations"])
    vocab = sorted(state["vocab"])
    rows = examples(lex, vocab)
    weights = {word: fit(rows, word) for word in FORMS}
    majority = dict(state["pronunciations"], **{"and": FORMS["and"][3]})
    for name, forms in (("fulland", {}), ("both", {"the": []})):
        folder = args.output/name
        folder.mkdir(parents=True)
        bundle = dict(state, pronunciations=majority, forms=dict(phones=vocab, weights=forms))
        torch.save(bundle, folder/"attention.pt")
    for name, selection in (("article", {"the": []}), ("link", {"the": [], "to": weights["to"]}),
                            ("conjunction", {"and": weights["and"]}), ("learned", weights)):
        folder = args.output/name
        folder.mkdir(parents=True)
        state["forms"] = dict(phones=vocab, weights=selection)
        torch.save(state, folder/"attention.pt")
