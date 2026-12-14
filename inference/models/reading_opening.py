# SPDX-License-Identifier: GPL-3.0-only
"""Joint pitch and timing corrections on a sentence's first likely accent."""

import numpy as np
import torch
from torch import nn

from inference.frontend.clauses import WIDTH
from inference.frontend.lexical_features import GROUPS
from inference.models.reading_word_timing import integer_budget, resize_phones


def opening(words):
    """Prefer an early content word or explicit contrast over a leading determiner."""
    for i, word in enumerate(words[:4]):
        if word in {"not", "never", "only", "no"} or not any(word in group for group in GROUPS):
            return i
    return None


def features(rows, index, semantic):
    row = rows[index]
    if not semantic:
        row = torch.cat((row[:WIDTH+1], row[-4:]))
    return torch.cat((row, row.new_tensor([index/3, min(len(rows), 30)/30])))


class Opening(nn.Module):
    def __init__(self, size, width):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Dropout(.2),
                                  nn.Linear(width, 3))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x):
        length, register, slope = self.body(x).tanh().unbind(-1)
        return torch.stack((.22*length, .36*register-.19*slope, .36*register+.19*slope), -1)


def retime(frames, words, silence, changes):
    """Resize only the selected phones, preserving silence and all other frames."""
    starts = np.flatnonzero(frames[:, -1] < -1+2/(7*np.exp(frames[:, -2])))
    counts = np.diff(np.r_[starts, len(frames)])
    revised = counts.copy()
    for index, delta in changes.items():
        ids = np.flatnonzero((words[starts] == index) & (frames[starts, 2] != silence))
        old = counts[ids]
        if not len(old):
            continue
        minimum = np.minimum(old, 2)
        budget = max(int(minimum.sum()), round(old.sum()*np.exp(delta)))
        revised[ids] = integer_budget(old*budget/old.sum(), minimum, budget)
    return resize_phones(frames, starts, counts, revised)


def adjust(frames, rows, lengths, parts, words, voiced, silence, config):
    from inference.models.reading_word_accent import contour_shift

    tokens = [w for group, _, _ in parts for w in group]
    locations, values = [], []
    offset = 0
    for length in lengths:
        index = opening(tokens[offset:offset+length])
        if index is not None and length >= 4:
            locations.append(offset+index)
            values.append(features(rows[offset:offset+length], index, config["semantic"]))
        offset += length
    if not values:
        return frames
    model = Opening(len(values[0]), config["width"]).to(rows.device).eval()
    predictions = []
    for state in config["states"]:
        model.load_state_dict(state)
        predictions.append(model(torch.stack(values)))
    delta = torch.stack(predictions).mean(0).cpu().numpy()
    correction = np.zeros((len(rows), 2), np.float32)
    correction[locations] = delta[:, 1:]
    shift = contour_shift(correction, words, frames[:, 2] != silence, voiced)
    frames[:, -3] += np.convolve(np.pad(shift, 2), [.1, .2, .4, .2, .1], mode="valid")
    return retime(frames, words, silence, dict(zip(locations, delta[:, 0], strict=True)))
