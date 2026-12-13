# SPDX-License-Identifier: GPL-3.0-only
"""Predict pause probabilities and gap length using contextual token representations."""

import numpy as np
import torch
from torch import nn

from inference.models.reading_breaks import describe, syntax, parse


def features(doc, words, mark, previous):
    base = np.asarray([describe(words, i, mark, previous)+syntax(doc, i)
                       for i in range(2, len(words)-1)], dtype=np.float32)
    if doc.tensor.shape != (len(words), 96):
        raise ValueError("Expected spaCy English small contextual features")
    return np.column_stack([base, doc.tensor[1:-2], doc.tensor[2:-1]])


LEVELS = (40, 80, 120, 180, 240, 320, 500)


def network(size, outputs):
    return nn.Sequential(nn.Linear(size, 96), nn.SiLU(), nn.Dropout(.2),
                         nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, outputs))


def inputs(x, contextual):
    return torch.cat([x[:, :-192], .25*x[:, -192:]], 1) if contextual else x[:, :-192]


def best_per_clause(p, groups):
    result = torch.zeros_like(p)
    for group in groups.unique_consecutive():
        ids = torch.where(groups == group)[0]
        i = ids[p[ids].argmax()]
        result[i] = p[i]
    return result


def logits(net, x, ordered):
    raw = net(x)
    if not ordered:
        return raw
    # Eight mutually exclusive gap bins. Compare mass on each side of every cut.
    below = raw.logcumsumexp(-1)[:, :-1]
    above = raw.flip(-1).logcumsumexp(-1).flip(-1)[:, 1:]
    return above-below


def probabilities(bundle, raw):
    x = inputs(raw, bundle["contextual"])
    preds = []
    ordered = bundle.get("ordered", False)
    for state in bundle["states"]:
        net = network(x.size(1), len(bundle["levels"])+int(ordered))
        net.load_state_dict(state)
        preds.append(logits(net.eval(), x, ordered).sigmoid())
    return torch.stack(preds).mean(0)


def duration(scores):
    # Invert the survival curve by linear interpolation at the median.
    # Independent outputs can cross. Anchor the interpolation at the
    # detection threshold so a selected pause always lasts at least 120 ms.
    levels = (0, *LEVELS)
    previous = 1.
    for i, current in enumerate(scores):
        if current < .5 and (i >= LEVELS.index(120) or scores[LEVELS.index(120)] < .5):
            fraction = (previous-.5)/(previous-current)
            return levels[i]+fraction*(levels[i+1]-levels[i])
        previous = current
    return levels[-1]


@torch.inference_mode()
def predict(text, bundle):
    from inference.frontend.clauses import clauses
    if tuple(bundle["levels"]) != LEVELS:
        raise ValueError("Expected all seven gap thresholds")
    rows = []
    previous, offset = "", 0
    for words, mark in clauses(text, complete=True):
        if len(words) >= 4:
            rows.append((offset, words, mark, previous))
        previous, offset = mark, offset+len(words)
    if not rows:
        return {}
    if bundle.get("sentence_context"):
        from inference.models.reading_phrasing import score
        scores = score(text, rows, bundle)
    elif "semantic" in bundle:
        from inference.models.reading_semantics import score
        scores = score(rows, bundle)
    else:
        data = [features(doc, *row[1:]) for doc, row in parse(rows)]
        scores = probabilities(bundle, torch.from_numpy(np.concatenate(data)))
    result = {}
    for row, block in zip(rows, scores.split([len(row[1])-3 for row in rows]), strict=True):
        if "spacing" in bundle:
            from inference.models.reading_breaths import select
            peaks = select(block, bundle["threshold"], bundle["spacing"])
            result.update({row[0]+i+2: ms/1000 for i, ms in peaks.items()})
            continue
        p = block[:, LEVELS.index(120)]
        i = int(p.argmax())
        if p[i] >= .5:
            result[row[0]+i+2] = duration(block[i].tolist())/1000
    return result
