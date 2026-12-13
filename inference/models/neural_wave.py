# SPDX-License-Identifier: GPL-3.0-only
"""Direct neural baselines with a pitch clock and learned waveform output."""

import math

import torch
from torch import nn
import torch.nn.functional as F

from inference.playback.wav import HOP, SR

NEURAL = {"frames": (128, False), "conv": (128, True),
          "frames-wide": (256, False), "conv-wide": (256, True)}
STRIDE = 16


class WaveHead(nn.Module):
    """Generate overlapping PCM blocks from text features and periodic coordinates."""

    def __init__(self, kind):
        super().__init__()
        width, temporal = NEURAL[kind]
        self.condition = nn.Linear(128, width)
        self.project = nn.Linear(32, width)
        self.blocks = nn.ModuleList()
        for dilation in (1, 2, 4, 8):
            # One three-tap layer or three pointwise layers with equal channel width.
            if temporal:
                layer = nn.Sequential(nn.SiLU(), nn.Conv1d(width, width, 3,
                                                           dilation=dilation, padding=dilation))
            else:
                layer = nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                      nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
            self.blocks.append(layer)
        self.temporal = temporal
        self.output = nn.Linear(width, 2*STRIDE)
        self.register_buffer("window", torch.hann_window(2*STRIDE))

    def forward(self, hidden, hz):
        steps = HOP//STRIDE
        condition = self.condition(hidden).transpose(1, 2)
        h = F.interpolate(condition, scale_factor=steps, mode="linear",
                          align_corners=False).transpose(1, 2)
        # No target features enter the decoder. Truncate accumulated pitch gradients.
        increment = hz.detach().double()*HOP/SR
        phase = (increment.cumsum(1)-increment).remainder(1).float()
        t = (torch.arange(steps, device=h.device)+.5)*STRIDE/SR
        cycle = (phase[..., None]+hz[..., None]*t).flatten(1)
        angle = cycle[..., None]*(2*math.pi*torch.arange(1, 13, device=h.device))
        gen = None if self.training else torch.Generator(device=h.device).manual_seed(320)
        noise = torch.randn((*cycle.shape, 8), generator=gen, device=h.device)
        h = h+self.project(torch.cat((angle.cos(), angle.sin(), noise), -1))
        if self.temporal:
            h = h.transpose(1, 2)
        for layer in self.blocks:
            h = h+layer(h)
        if self.temporal:
            h = h.transpose(1, 2)
        blocks = self.output(F.silu(h)).float()*(self.window*.03)
        left, right = blocks.chunk(2, dim=-1)
        overlap = F.pad(left, (0, 0, 0, 1))+F.pad(right, (0, 0, 1, 0))
        return overlap.flatten(1)[:, STRIDE//2:-STRIDE//2]
