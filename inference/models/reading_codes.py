# SPDX-License-Identifier: GPL-3.0-only
"""Predict one discrete prosody pattern per punctuation unit from text alone."""

import torch
from torch import nn
from inference.models.reading_prominence import SentencePitch

BINS = 8


def basis(valid):
    """Interpolate knots over word centres, ignoring padding."""
    length = valid.sum(1, keepdim=True).clamp_min(1)
    position = (torch.arange(valid.size(1), device=valid.device)+.5)/length
    grid = torch.arange(BINS, device=valid.device)
    distance = (position[..., None]*BINS-.5).clamp(0, BINS-1)-grid
    return (1-distance.abs()).relu()*valid[..., None]


class Codes(SentencePitch):
    def __init__(self, width, depth, size, residual, choice="mean"):
        super().__init__(width, depth, conditioned=True)
        self.choice = choice
        self.residual = residual
        self.register_buffer("book", torch.zeros(size, BINS, 3))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, size+3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def predict(self, x, valid):
        h = self.head(self.encode(x, valid))*valid[..., None]
        logits = h[..., 3:].sum(1)/valid.sum(1, keepdim=True).clamp_min(1)
        prob = logits.softmax(1)
        if self.choice == "top":
            template = self.book[logits.argmax(1)]
        else:
            template = (prob @ self.book.flatten(1)).view(-1, BINS, 3)
        pattern = basis(valid) @ template
        if self.residual:
            pattern = (pattern+h[..., :3]).tanh()
        return pattern, logits

    def forward(self, x, valid):
        return self.predict(x, valid)[0]
