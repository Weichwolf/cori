# SPDX-License-Identifier: GPL-3.0-only
"""Refine the reader's pitch using lexical stress and local phrase context."""

import torch
from torch import nn

from inference.frontend.clauses import WIDTH, STRESS_WIDTH
from inference.models.reading_net import Residual, PhraseContext


class Accent(nn.Module):
    def __init__(self, width=64, local=False, phrase=False):
        super().__init__()
        self.local = local or phrase
        self.project = nn.Linear(WIDTH+STRESS_WIDTH+5, width)
        self.blocks = nn.ModuleList(Residual(width, d) for d in (1, 2, 4, 8))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        if phrase:
            self.phrase = PhraseContext(width)
            self.slow = nn.Linear(width, 1, bias=False)

    def forward(self, x, valid, pitch, probability, energy):
        inputs = torch.cat((x[..., 10:], torch.stack((pitch, probability, energy), -1)), -1)
        mask = valid.unsqueeze(-1)
        h = self.project(inputs)*mask
        for block in self.blocks:
            h = block(h, mask)
        delta = self.head(h).squeeze(-1).float()*valid
        if self.local:
            # Remove the slow shift in voiced pitch, retaining brief accents.
            def smooth(z):
                return nn.functional.avg_pool1d(z[:, None], 31, 1, 15).squeeze(1)
            weight = probability*valid
            delta = (delta-smooth(delta*weight)/smooth(weight).clamp_min(.01))*valid
        if hasattr(self, "phrase"):
            delta = delta+self.slow(self.phrase(h, mask)).squeeze(-1).float()*valid
        return pitch+delta
