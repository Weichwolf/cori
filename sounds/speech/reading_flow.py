# SPDX-License-Identifier: GPL-3.0-only
"""Conditional flow matching on residual log spectra."""

import torch
from torch import nn


class Flow(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.project = nn.Linear(160, width)
        self.time = nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.LayerNorm(width), Temporal(width, d), nn.Linear(width, width)
        ) for d in (1, 2, 4, 8, 2, 1))
        self.out = nn.Linear(width, 80)

    def forward(self, mel, valid, noise, t):
        phase = t*torch.pi
        z = self.project(torch.cat(((mel+6)/3, noise), -1))
        z = z+self.time(torch.cat((t, phase.sin(), phase.cos()), -1))
        for norm, conv, linear in self.blocks:
            z = z+linear(conv(norm(z)*valid[..., None]))
        return self.out(z).float()

    def sample(self, mel, valid, scale, steps=8):
        rng = torch.Generator().manual_seed(435)
        noise = torch.randn(mel.shape, generator=rng).to(mel.device)*scale
        for i in range(steps):
            t = mel.new_full((len(mel), 1, 1), i/steps)
            noise = noise+self(mel, valid, noise, t)/steps
        gate = ((mel.amax(-1)+5)/3).clamp(0, 1)*valid
        return mel+gate[..., None]*noise.clamp(-3, 3)


class Temporal(nn.Conv1d):
    def __init__(self, width, dilation):
        super().__init__(width, width*2, 3, padding=dilation, dilation=dilation)

    def forward(self, x):
        return nn.functional.glu(super().forward(x.transpose(1, 2)), 1).transpose(1, 2)
