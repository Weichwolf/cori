# SPDX-License-Identifier: GPL-3.0-only
"""Shape the spectral envelope from local and phrase-scale energy contours."""

import torch
from torch import nn
from torch.nn import functional as F

from inference.frontend.clauses import WIDTH, STRESS_WIDTH


def smooth(x, mask, width):
    """Moving average over active neighbours with shortened boundary windows."""
    def total(z):
        z = F.pad(z.cumsum(1), (0, 0, 1, 0))
        i = torch.arange(x.size(1), device=x.device)
        return z[:, (i+width//2+1).clamp_max(x.size(1))]-z[:, (i-width//2).clamp_min(0)]
    weight = mask[..., None].float()
    return total(x.float()*weight)/total(weight).clamp_min(1)


def level(mel):
    return .5*torch.logsumexp(2*mel.float(), -1, keepdim=True)


class Levels(nn.Module):
    def __init__(self, width, knots, context):
        super().__init__()
        self.context = context
        self.inputs = nn.Sequential(nn.Linear(80+WIDTH+STRESS_WIDTH+3, width), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(width*(4 if context else 1), width), nn.SiLU(),
                                  nn.Linear(width, knots))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, mel, rows, valid):
        lexical = rows[..., 10:10+WIDTH+STRESS_WIDTH]
        x = torch.cat(((mel+6)/3, lexical, rows[..., -2:], (level(mel)+2)/3), -1)
        h = self.inputs(x)
        active = (mel.amax(-1) > -5) & valid
        if self.context:
            h = torch.cat([h, *(smooth(h, active, width) for width in (9, 41, 121))], -1)
        delta = self.head(h).float().tanh()*.8
        if delta.size(-1) > 1:
            delta = F.interpolate(delta, size=80, mode="linear", align_corners=True)
        gain = smooth(delta, active, 5)
        gate = ((mel.amax(-1)+5)/3).clamp(0, 1)*valid
        return mel+gate[..., None]*gain
