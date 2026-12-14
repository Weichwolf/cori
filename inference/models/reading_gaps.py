# SPDX-License-Identifier: GPL-3.0-only
"""Estimate printed pause durations including punctuation read without a pause."""


import torch
from torch import nn

from inference.frontend.clauses import clauses, MARKS
from inference.frontend.lexical_features import lexical, SYLLABLE

BINS = 33
STEP_MS = 50


def boundaries(text):
    parts = list(clauses(text, complete=True))
    offset = 0
    for i, ((left, mark), (right, following)) in enumerate(zip(parts, parts[1:])):
        offset += len(left)
        previous = parts[i-1][1] if i else ""
        values = [int(x == label) for x in (previous, mark, following) for label in MARKS]
        for words in (left, right):
            syllables = sum(max(1, len(SYLLABLE.findall(w))) for w in words)
            values.extend([min(syllables, 25)/10, min(len(words), 16)/8, len(words) == 1,
                           len(words) <= 2, len(words) <= 4, len(words) >= 10])
        for word in (left[0], left[-2] if len(left)>1 else "", left[-1],
                     right[0], right[1] if len(right)>1 else ""):
            values.extend(lexical(word))
        for word in (left[-1], right[0]):
            values.extend(word == w for w in ("and", "but", "for", "as", "in", "that",
                                              "who", "which", "or", "when", "i", "he", "she"))
            values.append(word in ("said", "answered", "replied", "cried", "asked"))
        yield offset, mark, values


def network(size):
    return nn.Sequential(nn.Linear(size, 64), nn.SiLU(), nn.Dropout(.15), nn.Linear(64, BINS))


def median(prob):
    cdf = prob.cumsum(-1)
    idx = (cdf < .5).sum(-1, keepdim=True).clamp_max(BINS-1)
    fraction = (cdf.gather(1, idx)-.5)/prob.gather(1, idx).clamp_min(1e-6)
    return ((idx.float()+.5-fraction)*STEP_MS).flatten().clamp_min(0)


@torch.inference_mode()
def durations(text, weights, marks=MARKS, *, inside=False):
    if "states" in weights:
        from inference.models.reading_punctuation import durations as contextual_durations
        return contextual_durations(text, weights, marks, inside=inside)
    rows = list(boundaries(text))
    if not rows:
        return []
    x = torch.tensor([r[2] for r in rows], dtype=torch.float32)
    net = network(x.size(1))
    net.load_state_dict(weights)
    predictions = median(net.eval()(x).softmax(-1)).tolist()
    return [ms if mark in marks else None
            for (_, mark, _), ms in zip(rows, predictions, strict=True)]
