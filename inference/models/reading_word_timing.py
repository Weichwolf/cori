# SPDX-License-Identifier: GPL-3.0-only
"""Predict within-clause word duration changes and preserve the speech budget."""

import numpy as np
import torch
from torch import nn

from inference.models.reading_prominence import SentencePitch
from inference.models.reading_word_surprisal import INFORMATION_WIDTH


class WordTiming(SentencePitch):
    def __init__(self):
        super().__init__(64, 1, conditioned=True)
        self.project[0] = nn.Linear(self.project[0].in_features+INFORMATION_WIDTH, 64)
        self.head[-1] = nn.Linear(64, 1)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, rows, valid):
        return .20*self.head(self.encode(rows, valid)).squeeze(-1).tanh()*valid


def integer_budget(desired, minimum, budget):
    """Round lengths under a fixed budget and per-item lower bounds."""
    actual = np.maximum(minimum, np.floor(desired).astype(int))
    while actual.sum() < budget:
        actual[np.argmax(desired-actual)] += 1
    while actual.sum() > budget:
        actual[np.argmax(np.where(actual > minimum, actual-desired, -np.inf))] -= 1
    return actual


def redistribute(frames, parts, changes, silence):
    """Change spoken phone lengths while preserving clause speech time and gaps."""
    starts = np.flatnonzero(frames[:, -1] < -1+2/(7*np.exp(frames[:, -2])))
    original = np.diff(np.r_[starts, len(frames)])
    revised = original.copy()
    speech = frames[starts, 2] != silence
    words = (frames[starts, 7] == 1).cumsum()-1
    cursor = 0
    for tokens, _, _ in parts:
        ids = np.arange(cursor, cursor+len(tokens))
        phones = [np.flatnonzero(speech & (words == word)) for word in ids]
        if any(not len(span) for span in phones):
            raise ValueError("Expected spoken phones in each word")
        budgets = np.array([original[span].sum() for span in phones])
        minimum = np.array([np.minimum(original[span], 2).sum() for span in phones])
        desired = budgets*np.exp(changes[ids])
        desired *= budgets.sum()/desired.sum()
        actual = integer_budget(desired, minimum, budgets.sum())
        for span, size in zip(phones, actual, strict=True):
            previous = original[span]
            if size != previous.sum():
                revised[span] = integer_budget(previous*size/previous.sum(), np.minimum(previous, 2), size)
        cursor += len(tokens)
    if cursor != len(changes) or revised.sum() != len(frames):
        raise ValueError("Pace-preserving word allocation changed the sentence clock")
    return resize_phones(frames, starts, original, revised)


def resize_phones(frames, starts, original, revised):
    """Preserve the prominence contour on each resized phone's new clock."""
    if np.array_equal(original, revised):
        return frames
    out = []
    for start, old, new in zip(starts, original, revised, strict=True):
        segment = frames[start:start+old]
        if old != new:
            fraction = (np.arange(new)+.5)/new
            positions = fraction*old-.5
            scaled = segment[(fraction*old).astype(int)].copy()
            scaled[:, -3] = np.interp(positions, np.arange(old), segment[:, -3])
            scaled[:, -2] = np.log(new/7)
            scaled[:, -1] = 2*fraction-1
            segment = scaled
        out.append(segment)
    return np.concatenate(out)


@torch.inference_mode()
def predict(rows, lengths, config):
    model = WordTiming().to(rows.device).eval()
    packed = nn.utils.rnn.pad_sequence(rows.split(lengths), batch_first=True)
    valid = torch.arange(packed.shape[1], device=rows.device) < rows.new_tensor(lengths)[:, None]
    output = []
    for weights in config["states"]:
        model.load_state_dict(weights)
        output.append(model(packed, valid)[valid])
    return torch.stack(output).mean(0).cpu().numpy()
