# SPDX-License-Identifier: GPL-3.0-only
"""Refine spectral detail on the reader's predicted phone clock."""

import torch
from torch import nn


class Detail(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.project = nn.Linear(80, width)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv1d(width, width*2, 3, padding=d, dilation=d),
            nn.GLU(1), nn.Conv1d(width, width, 1)
        ) for d in (1, 2, 4, 2, 1))
        self.output = nn.Linear(width, 80)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, mel, valid):
        mask = valid[:, None]
        z = self.project((mel+6)/3).transpose(1, 2)
        for block in self.blocks:
            z = z+block(z*mask)
        gate = ((mel.amax(-1)+5)/3).clamp(0, 1)*valid
        correction = self.output(z.transpose(1, 2)).float()
        return mel+gate[..., None]*1.5*torch.tanh(correction)


class Critic(nn.Module):
    """Training-only local realism scores over the 80 mel channels."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Conv1d(ch, 128, 3, padding=d, dilation=d)
                                    for ch, d in ((80, 1), (128, 1), (128, 2), (128, 4)))
        self.output = nn.Conv1d(128, 1, 1)

    def forward(self, mel, valid):
        z = ((mel+6)/3).transpose(1, 2)
        for block in self.blocks:
            z = torch.nn.functional.leaky_relu(block(z*valid[:, None]), .2)
        return self.output(z).float()[:, 0]
