# SPDX-License-Identifier: GPL-3.0-only
"""Sentence-scale context and frame-scale detail for log-Mel prediction."""

import torch
from torch import nn
from torch.nn import functional as F

from inference.models.reading_codec import shape_correction


class SpectralBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.temporal = nn.Conv1d(width, width, 5, padding=2*dilation,
                                  dilation=dilation, groups=width)
        self.expand = nn.Linear(width, 4*width)
        self.project = nn.Linear(2*width, width)

    def forward(self, frames, mask):
        z = self.temporal((self.norm(frames)*mask).transpose(1, 2)).transpose(1, 2)
        left, right = self.expand(z).chunk(2, dim=-1)
        return (frames+self.project(F.silu(left)*right))*mask


class SpectralContext(nn.Module):
    """Refine a frozen reader's spectrum without changing its duration clock."""

    def __init__(self, channels, width, silence):
        super().__init__()
        self.silence = silence
        self.hidden = nn.LayerNorm(channels)
        self.input = nn.Linear(channels+80, width)
        self.local = nn.ModuleList(SpectralBlock(width, d) for d in (1, 2, 4))
        self.coarse = nn.ModuleList(SpectralBlock(width, d) for d in (1, 2))
        self.attention = nn.ModuleList(nn.TransformerEncoderLayer(
            width, 4, dim_feedforward=2*width, dropout=0.,
            activation="gelu", batch_first=True, norm_first=True) for _ in range(2))
        self.context = nn.Linear(width, width)
        self.detail = nn.ModuleList(SpectralBlock(width, d) for d in (4, 2, 1))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 80))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, hidden, mel, valid, phones, voice):
        mask = valid[..., None]
        high = self.input(torch.cat((self.hidden(hidden), (mel+6)/3), dim=-1))*mask
        for layer in self.local:
            high = layer(high, mask)

        stride = 8
        right = (-high.shape[1]) % stride
        count = F.pad(mask, (0, 0, 0, right)).unflatten(1, (-1, stride)).sum(2)
        pooled = F.pad(high, (0, 0, 0, right)).unflatten(1, (-1, stride)).sum(2)
        active = count > 0
        pooled = pooled/count.clamp_min(1)
        for layer in self.coarse:
            pooled = layer(pooled, active)
        # Even wholly padded rows need an unmasked key for finite attention.
        keys = active.squeeze(-1).clone()
        keys[:, 0] = True
        for layer in self.attention:
            pooled = layer(pooled, src_key_padding_mask=~keys)*active
        context = self.context(pooled).repeat_interleave(stride, dim=1)[:, :high.shape[1]]
        high = (high+context)*mask
        for layer in self.detail:
            high = layer(high, mask)
        correction = 1.5*(self.output(high).float()/1.5).tanh()
        correction = shape_correction(correction, voice, "protected")
        speech = valid & (phones != self.silence)
        return mel+correction*speech[..., None]
