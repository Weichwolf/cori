# SPDX-License-Identifier: GPL-3.0-only
"""Standalone direct waveform pilot models."""

import torch
from torch import nn

from inference.frontend.clauses import WIDTH
from inference.models.neural_wave import WaveHead


class FrameNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.transpose(1, 2)).transpose(1, 2)


class FrameEncoder(nn.Module):
    def __init__(self, size, clauses):
        super().__init__()
        self.features = 10+WIDTH if clauses else 10
        self.embed = nn.Embedding(size, 24)
        self.encode = nn.Sequential(nn.Linear(115+self.features, 192), nn.SiLU(), nn.Linear(192, 128))
        self.duration = nn.Linear(128, 1)
        self.clock = nn.Linear(2, 128)
        self.blocks = nn.ModuleList(nn.Sequential(
            FrameNorm(128), nn.SiLU(), nn.Conv1d(128, 128, 3, padding=d, dilation=d))
            for d in (1, 2, 4, 8, 4, 2, 1))

    def phones(self, x):
        emb = self.embed(x[..., :5].long()).flatten(-2)
        h = self.encode(torch.cat((emb, x[..., 5:self.features]), -1))
        return h, self.duration(h).squeeze(-1)

    def frames(self, x):
        h, dur = self.phones(x)
        h = (h+self.clock(x[..., -2:])).transpose(1, 2)
        for block in self.blocks:
            h = h+block(h)
        return h, dur


class Controller(FrameEncoder):
    def __init__(self, size, kind, clauses=False, pitch_head=False):
        super().__init__(size, clauses)
        self.pitch_head = pitch_head
        self.wave = WaveHead(kind)
        self.head = nn.Linear(128, 2)

    def forward(self, x):
        h, dur = self.frames(x)
        y = self.head(h.transpose(1, 2))
        logit = y[..., 0].float()/4 if self.pitch_head else y[..., 0]
        hz = 194*torch.exp(.78*torch.tanh(logit))
        # In supervised mode, keep oscillatory gradients out of the F0 head.
        phase_hz = hz.detach() if self.pitch_head else hz
        return self.wave(h.transpose(1, 2), phase_hz), dur, y[..., 1], hz
