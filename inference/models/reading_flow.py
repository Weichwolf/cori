# SPDX-License-Identifier: GPL-3.0-only
"""Conditional flow matching on residual log spectra."""

import torch
from torch import nn


class Flow(nn.Module):
    def __init__(self, width, pitched=False, protect=False, *, channels=0, direct=False):
        super().__init__()
        self.pitched = pitched
        self.protect = protect
        self.direct = direct
        self.context = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 64)) if channels else None
        self.project = nn.Linear(160+64*pitched+64*bool(channels), width)
        self.time = nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.LayerNorm(width), Temporal(width, d), nn.Linear(width, width)
        ) for d in (1, 2, 4, 8, 2, 1))
        self.out = nn.Linear(width, 80)
        if channels:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def conditioning(self, prosody, hidden=None):
        fields = []
        if self.pitched:
            if prosody is None:
                raise ValueError("Pitch-conditioned flow requires pitch and voicing")
            tone, probability = prosody.split(1, -1)
            centres = torch.linspace(-3.6, 3.6, 64, device=tone.device)
            fields.append(4*probability*torch.exp(-((tone-centres)/.14).square()))
        if self.context is not None:
            if hidden is None:
                raise ValueError("Contextual flow requires decoder states")
            fields.append(self.context(hidden))
        return torch.cat(fields, -1) if fields else None

    def forward(self, mel, valid, noise, t, condition=None):
        phase = t*torch.pi
        features = [(mel+6)/3, noise]
        if condition is not None:
            features.append(condition)
        z = self.project(torch.cat(features, -1))
        z = z+self.time(torch.cat((t, phase.sin(), phase.cos()), -1))
        for norm, conv, linear in self.blocks:
            z = z+linear(conv(norm(z)*valid[..., None]))
        return self.out(z).float()

    def sample(self, mel, valid, scale, steps=8, *, prosody=None, hidden=None):
        condition = self.conditioning(prosody, hidden)
        if scale and not self.direct:
            rng = torch.Generator().manual_seed(435)
            residual = torch.randn(mel.shape, generator=rng).to(mel.device)*scale
        else:
            residual = torch.zeros_like(mel)
        if self.direct:
            steps = 1
        for i in range(steps):
            t = mel.new_full((len(mel), 1, 1), i/steps)
            residual = residual+self(mel, valid, residual, t, condition)/steps
        return self.apply_residual(mel, residual, valid)

    def apply_residual(self, mel, residual, valid):
        gate = ((mel.amax(-1)+5)/3).clamp(0, 1)*valid
        residual = residual.clamp(-3, 3)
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
