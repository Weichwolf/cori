# SPDX-License-Identifier: GPL-3.0-only
"""Joint refinement of explicit frame controls and Vocos acoustic features."""

import torch
from torch import nn

from inference.models.reading_net import Residual


def head(width, outputs):
    layer = nn.Linear(width, outputs)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return nn.Sequential(nn.LayerNorm(width), layer)


class JointAcoustics(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.text = nn.Sequential(nn.LayerNorm(inputs), nn.Linear(inputs, width))
        self.prosody = nn.Linear(3, width)
        self.front = nn.ModuleList(Residual(width, d) for d in (1, 2, 4, 8, 16))
        self.controls = head(width, 3)
        self.spectrum = nn.Linear(80, width)
        self.back = nn.ModuleList(Residual(width, d) for d in (1, 2, 4, 8, 4, 2, 1))
        self.output = head(width, 80)

    def analyze(self, h, mask, pitch, voice, energy):
        features = torch.stack((pitch, voice.sigmoid(), energy), -1)
        z = (self.text(h)+self.prosody(features))*mask
        for block in self.front:
            z = block(z, mask)
        dp, dv, de = self.controls(z).float().unbind(-1)
        return z, pitch+.6*dp.tanh(), voice+2*dv.tanh(), energy+.6*de.tanh()

    def forward(self, z, mask, mel):
        z = (z+self.spectrum((mel+6)/2))*mask
        for block in self.back:
            z = block(z, mask)
        return mel+1.5*self.output(z).float().tanh()*mask
