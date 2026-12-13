# SPDX-License-Identifier: GPL-3.0-only
"""Measure predictability of substantial pauses inside unpunctuated clauses."""

from functools import lru_cache

import torch
from torch import nn

from inference.frontend.clauses import MARKS
from inference.frontend.lexical_features import features, lexical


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


@lru_cache(maxsize=1)
def parser():
    try:
        import en_core_web_sm
    except ImportError as error:
        raise ValueError("Syntax playback needs en_core_web_sm. See experiments/reports/neural-breaks.md") from error
    return en_core_web_sm.load(disable=["ner", "lemmatizer"])


def parse(rows):
    nlp = parser()
    from spacy.tokens import Doc
    docs = ((Doc(nlp.vocab, words=row[1]), row) for row in rows)
    yield from nlp.pipe(docs, as_tuples=True, batch_size=128)


def network(width):
    return nn.Sequential(nn.Linear(width, 96), nn.SiLU(), nn.Dropout(.2),
                         nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, 1))


@torch.inference_mode()
def predict_breaks(text, weights, threshold=.6):
    from inference.frontend.clauses import clauses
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
