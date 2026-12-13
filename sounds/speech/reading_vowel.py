# SPDX-License-Identifier: GPL-3.0-only
"""Localized corrections for ambiguous phone contexts."""

import numpy as np
import torch
from torch import nn


def revise(labels, onset, spans):
    """Change only the vowel symbol, retaining the aligned phone boundaries."""
    for _, _, start, end, words, *_ in spans:
        starts = np.flatnonzero(onset[start:end])+start
        for i, word in zip(starts, words, strict=True):
            if word == "said" and labels[i:i+3] == ["s", "aj", "d"]:
                labels[i+1] = "ɛ"


class Vowel(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.register_buffer("phones", torch.tensor([vocab[k] for k in ("s", "aj", "d")]))
        self.change = nn.Parameter(torch.zeros(3, 32))

    def matches(self, x):
        first, middle, last = self.phones.unbind()
        local = (x[..., :3] == first) & (x[..., 1:4] == middle) & (x[..., 2:5] == last)
        # The vowel and closing stop must continue the same word.
        return local & (x[..., 6:9] == 0) & (x[..., 7:10] == 0)

    def forward(self, embedded, x):
        match = self.matches(x)
        correction = match[..., None]*self.change
        return embedded+torch.nn.functional.pad(correction, (0, 0, 1, 1)).flatten(-2)


def exclude_rounded(labels, onset, spans):
    """Mark rounded onsets as glides so the plain stop fit ignores them."""
    for _, _, start, end, words, *_ in spans:
        starts = np.flatnonzero(onset[start:end])+start
        for i, word in zip(starts, words, strict=True):
            if word.startswith("qu") and labels[i:i+2] == ["k", "aj"]:
                labels[i] = "w"


class PlainStop(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.register_buffer("phones", torch.tensor([vocab["k"], vocab["aj"]]))
        self.change = nn.Parameter(torch.zeros(4, 32))

    def matches(self, x):
        pairs = x[..., :5].unfold(-1, 2, 1)
        return (pairs == self.phones).all(-1) & (x[..., 5:9] == 1) & (x[..., 6:10] == 0)

    def forward(self, embedded, x):
        match = self.matches(x)
        correction = match[..., None]*self.change
        return embedded+torch.nn.functional.pad(correction, (0, 0, 1, 0)).flatten(-2)


def mask_coda(x, ids):
    """Hide the misleading /t/ cue only while encoding initial /k aj/."""
    stop, vowel, coda, replacement = ids
    result = x.clone()
    for i in (1, 2):
        match = ((x[..., i] == stop) & (x[..., i+1] == vowel) & (x[..., i+2] == coda)
                 & (x[..., i+5] == 1) & (x[..., i+6] == 0) & (x[..., i+7] == 0))
        result[..., i+2].masked_fill_(match, replacement)
    return result
