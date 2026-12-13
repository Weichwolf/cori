# SPDX-License-Identifier: GPL-3.0-only
"""Joint inference over unpunctuated word boundaries within a clause."""

import torch
from torch import nn
import torch.nn.functional as F

from inference.models.reading_boundaries import LEVELS, duration
from inference.backends.reading_graphs import ensemble


class Breath(nn.Module):
    """Share evidence between nearby candidate positions without crossing padding."""

    def __init__(self, size, width, depth, extra=0):
        super().__init__()
        self.front = nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Dropout(.25))
        self.blocks = nn.ModuleList(nn.Conv1d(width, width, 3, padding=d, dilation=d)
                                    for d in (1, 2, 4)[:depth])
        self.head = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, len(LEVELS)+4+extra))

    def forward(self, x, valid):
        mask = valid.unsqueeze(-1)
        h = self.front(x)*mask
        for conv in self.blocks:
            z = conv(h.transpose(1, 2)).transpose(1, 2)
            h = (h+F.silu(z))*mask
        return self.head(h)*mask


def probabilities(x, lengths, bundle):
    from torch.nn.utils.rnn import pad_sequence
    padded = pad_sequence(x.split(lengths), batch_first=True)
    valid = torch.arange(padded.size(1)) < torch.tensor(lengths)[:, None]
    class Probabilities(Breath):
        def forward(self, values, mask):
            return super().forward(values, mask)[..., :len(LEVELS)].sigmoid()

    factory = lambda: Probabilities(x.size(1), bundle["width"], bundle["depth"], bundle.get("extra", 0))
    return ensemble("boundaries", factory, bundle["states"], padded, valid)[valid]


def select(scores, threshold=.5, spacing=5):
    """Take high-confidence peaks first. Require space for a phrase between breaks."""
    confidence = scores[:, LEVELS.index(120)]
    chosen = {}
    for i in confidence.argsort(descending=True, stable=True).tolist():
        if confidence[i] < threshold:
            break
        if all(abs(i-j) >= spacing for j in chosen):
            chosen[i] = duration(scores[i].tolist())
    return chosen
