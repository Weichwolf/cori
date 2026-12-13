# SPDX-License-Identifier: GPL-3.0-only
"""Estimate quiet and breathier pause spectra from timing and clause context."""


import torch
from torch import nn

from inference.frontend.clauses import WIDTH


class Inhale(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(WIDTH+7, 96), nn.SiLU(), nn.Linear(96, 96),
                                 nn.SiLU(), nn.Linear(96, 160))

    def forward(self, x):
        clock = x[..., -2:]
        duration = clock[..., :1].exp()*7
        position = (clock[..., 1:]+1)*.5
        elapsed, left = position*duration, (1-position)*duration
        h = torch.cat((x[..., 10:10+WIDTH], clock, elapsed/50, left/50,
                       (-elapsed/10).exp(), (-left/10).exp(), (-elapsed/30).exp()), -1)
        base, extra = self.net(h).chunk(2, dim=-1)
        median = base-9
        return median, median+nn.functional.softplus(extra)


def condition(model, x, mel, mix):
    median, upper = model(x)
    if mix == "long":
        # Preserve the original short gaps. Gradually introduce the stronger
        # early breath as the pause grows from about 0.58 s to 0.93 s.
        duration = 7*x[..., -2:-1].exp()
        strength = ((duration-50)/30).clamp(0, 1)
        shaped = median+.6*(upper-median)
        source = mel+strength*(shaped-mel)
    else:
        source = median+mix*(upper-median)
    return torch.where((x[..., 2] == 1).unsqueeze(-1), source, mel)
