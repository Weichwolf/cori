# SPDX-License-Identifier: GPL-3.0-only
"""Smooth spectral gains conditioned on predicted speech and lexical stress."""

import torch
from torch import nn
from torch.nn.functional import interpolate
from inference.frontend.clauses import WIDTH, STRESS_WIDTH


def stress(rows):
    start = 10+WIDTH
    if rows.size(-1) < start+STRESS_WIDTH+2:
        raise ValueError("Missing lexical stress or phone clocks")
    return rows[..., start:start+STRESS_WIDTH]


class Dynamics(nn.Module):
    def __init__(self, lexical):
        super().__init__()
        self.lexical = lexical
        inputs = 80+(STRESS_WIDTH+2 if lexical else 0)
        self.net = nn.Sequential(nn.Linear(inputs, 64), nn.SiLU(), nn.Linear(64, 8))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, mel, rows):
        features = (mel+6)/3
        if self.lexical:
            features = torch.cat((features, stress(rows), rows[..., -2:]), -1)
        knots = .8*self.net(features).float().tanh()
        gain = interpolate(knots, size=80, mode="linear", align_corners=True)
        active = ((mel.amax(-1, keepdim=True)+5)/3).clamp(0, 1)
        return mel+active*gain
