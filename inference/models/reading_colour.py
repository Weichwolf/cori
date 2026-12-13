# SPDX-License-Identifier: GPL-3.0-only
"""Predict bounded corrections to the speech spectrum before waveform decoding."""

import torch
from torch import nn


class Colour(nn.Module):
    def __init__(self, width=0):
        super().__init__()
        if width:
            self.net = nn.Sequential(nn.Linear(80, width), nn.SiLU(), nn.Linear(width, 80))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        else:
            self.bias = nn.Parameter(torch.zeros(80))

    def forward(self, mel):
        # Keep quiet gaps on the original breathing path.
        gate = ((mel.amax(-1, keepdim=True)+5)/3).clamp(0, 1)
        raw = self.net((mel+6)/3) if hasattr(self, "net") else self.bias
        return mel+gate*raw.float().tanh()*.8
