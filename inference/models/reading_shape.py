# SPDX-License-Identifier: GPL-3.0-only
"""Clause register and centred pitch motion conditioned on a complete sentence."""

import torch
from torch import nn
from torch.nn import functional as F

from inference.models.reading_prominence import SentencePitch, WIDTH


def membership(starts, valid):
    ids = (starts.bool() & valid).long().cumsum(1)
    return (ids[:, :, None] == ids[:, None, :]) & valid[:, None, :] & valid[:, :, None]


def centre(shape, same, support):
    """Remove the mean of the predicted supported halves within each clause."""
    total = same.float() @ torch.stack([(shape*support).sum(-1), support.float().sum(-1)], -1)
    return shape-total[..., :1]/total[..., 1:].clamp_min(1)


def basis(position):
    grid = torch.arange(8, device=position.device)
    return (1-(position[..., None]*7-grid).abs()).relu()


class Shape(SentencePitch):
    def __init__(self, width, depth, variant, size=32, choice="mean"):
        super().__init__(width, depth, conditioned=True)
        self.variant = variant
        self.choice = choice
        self.register_buffer("book", torch.zeros(size, 8, 2))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, size+3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def predict(self, x, valid):
        raw = self.head(self.encode(x, valid))
        same = membership(x[..., WIDTH-5], valid)
        pooled = (same.float() @ raw)/same.sum(-1, keepdim=True).clamp_min(1)
        register, logits = pooled[..., :1], pooled[..., 3:]
        motion = raw[..., 1:3]
        if self.variant == "slope":
            # Integrate successive half-word differences from the clause onset.
            past = same.tril(-1).float() @ motion.sum(-1, keepdim=True)
            motion = past+motion.cumsum(-1)
        elif self.variant == "code":
            if self.choice == "top":
                knots = self.book[logits.argmax(-1)]
            else:
                knots = (logits.softmax(-1) @ self.book.flatten(1)).unflatten(-1, (8, 2))
            motion = (knots*basis(x[..., WIDTH-6])[..., None]).sum(-2)
        elif self.variant == "register":
            motion = torch.zeros_like(motion)
        shape = centre(motion, same, x[..., -2:] > 0)
        # Scale the entire clause together to preserve the register/shape split.
        pitch = register.tanh()+shape
        peak = pitch.abs().amax(-1)
        scale = (same*peak[:, None, :]).amax(-1, keepdim=True).clamp_min(1)
        return F.pad(pitch/scale*valid[..., None], (1, 0)), logits

    def forward(self, x, valid):
        return self.predict(x, valid)[0]
