# SPDX-License-Identifier: GPL-3.0-only
"""Conditional flow matching on residual log spectra."""

import torch
from torch import nn


class Flow(nn.Module):
    def __init__(self, width, pitched=False, protect=False):
        super().__init__()
        self.pitched = pitched
        self.protect = protect
        self.project = nn.Linear(224 if pitched else 160, width)
        self.time = nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.LayerNorm(width), Temporal(width, d), nn.Linear(width, width)
        ) for d in (1, 2, 4, 8, 2, 1))
        self.out = nn.Linear(width, 80)

    def conditioning(self, prosody):
        if not self.pitched:
            return None
        if prosody is None:
            raise ValueError("Pitch-conditioned flow requires pitch and voicing")
        tone, probability = prosody.split(1, -1)
        centres = torch.linspace(-3.6, 3.6, 64, device=tone.device)
        return 4*probability*torch.exp(-((tone-centres)/.14).square())

    def forward(self, mel, valid, noise, t, condition=None):
        phase = t*torch.pi
        features = [(mel+6)/3, noise]
        if self.pitched:
            features.append(condition)
        z = self.project(torch.cat(features, -1))
        z = z+self.time(torch.cat((t, phase.sin(), phase.cos()), -1))
        for norm, conv, linear in self.blocks:
            z = z+linear(conv(norm(z)*valid[..., None]))
        return self.out(z).float()

    def sample(self, mel, valid, scale, steps=8, *, prosody=None):
        condition = self.conditioning(prosody)
        rng = torch.Generator().manual_seed(435)
        noise = torch.randn(mel.shape, generator=rng).to(mel.device)*scale
        for i in range(steps):
            t = mel.new_full((len(mel), 1, 1), i/steps)
            noise = noise+self(mel, valid, noise, t, condition)/steps
        gate = ((mel.amax(-1)+5)/3).clamp(0, 1)*valid
        residual = noise.clamp(-3, 3)
        if self.protect:
            # Keep the fundamental and lower harmonics from the text predictor.
            taper = ((torch.arange(80, device=mel.device)-20)/20).clamp(0, 1)
            residual = residual*taper
        return mel+gate[..., None]*residual


class Temporal(nn.Conv1d):
    def __init__(self, width, dilation):
        super().__init__(width, width*2, 3, padding=dilation, dilation=dilation)

    def forward(self, x):
        return nn.functional.glu(super().forward(x.transpose(1, 2)), 1).transpose(1, 2)
