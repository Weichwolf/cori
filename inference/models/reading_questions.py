# SPDX-License-Identifier: GPL-3.0-only
"""A small text-conditioned pitch residual on the final voiced frames."""

import math

import numpy as np
import torch

from inference.frontend.clauses import clauses

WH = set("what which who whom where when whose why how".split())
AUX = set("am is are was were have has had can could do does did will would shall "
          "should may might must ought".split())
FRAMES = 16
CENTS = 5*math.log(2)/1200


def features(words):
    first = words[0].split("'")[0]
    aux = first in AUX or words[0].removesuffix("n't") in AUX or words[0] == "won't"
    wh = first in WH
    group = [aux, wh, not (aux or wh)]
    short = max(-1, min(1, (7-len(words))/4))
    return [*map(float, group), *(short*g for g in group)]


def annotate(text, phones, counts, frames, silence):
    """Attach the exclusive question end and text features before the clock."""
    starts = np.flatnonzero(phones[:, 7])
    borders = np.cumsum(np.r_[0, counts])[starts].tolist()+[len(frames)]
    hints = np.zeros((len(frames), 8), dtype=frames.dtype)
    i = 0
    for words, mark in clauses(text, complete=True):
        j = i+len(words)
        if mark == "?":
            hints[borders[i]:borders[j]] = [borders[j], silence, *features(words)]
        i = j
    if i != len(starts):
        raise ValueError("Inconsistent question boundaries")
    return np.column_stack((frames[:, :-2], hints, frames[:, -2:]))


def adjust(x, valid, pitch, voice, weights):
    hints = x[..., -10:-2]
    end, silence = hints[..., 0].long(), hints[..., 1]
    speech = valid & (x[..., 2] != silence) & (end > 0)
    prefix = torch.nn.functional.pad((speech & (voice > 0)).long().cumsum(1), (1, 0))
    remaining = prefix.gather(1, end)-prefix[:, 1:]
    curve = hints[..., 2:] @ weights
    offset = curve.gather(2, remaining.clamp(0, FRAMES-1).unsqueeze(2)).squeeze(2)
    return pitch+CENTS*offset*speech*(remaining < FRAMES)
