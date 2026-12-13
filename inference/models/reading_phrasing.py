# SPDX-License-Identifier: GPL-3.0-only
"""Sentence context for the location of pauses within intact clauses."""

import torch

from inference.models.reading_breaks import describe
from inference.models.reading_prominence import sentence_vectors


def features(parts, device):
    """Keep even short clauses in the context of neighbouring candidate pauses."""
    embeddings = sentence_vectors(parts, device)
    raw, offsets = [], []
    start = 0
    for words, mark, previous in parts:
        for i in range(2, len(words)-1):
            raw.append(describe(words, i, mark, previous))
            offsets.append(start+i)
        start += len(words)
    if start != len(embeddings):
        raise ValueError("Invalid sentence word count")
    if not offsets:
        return None
    idx = torch.tensor(offsets, device=device)
    return torch.cat([torch.tensor(raw, dtype=torch.float32, device=device),
                      .25*embeddings[idx-1], .25*embeddings[idx]], -1)


def score(text, rows, bundle):
    from inference.frontend.clauses import clauses
    from inference.models.reading_semantics import score as baseline, estimate
    parts = []
    previous = ""
    for words, mark in clauses(text, complete=True):
        parts.append((words, mark, previous))
        previous = mark
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = features(parts, device).cpu()
    p = estimate(x, [len(words)-3 for _,words,_,_ in rows], bundle)
    if "parent" in bundle:
        p = torch.lerp(p, baseline(rows, bundle["parent"]), .5)
    return p
