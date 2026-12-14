# SPDX-License-Identifier: GPL-3.0-only
"""Coarse self-attention inside the pitch-conditioned acoustic decoder."""

import torch
from torch import nn

from inference.models.reading_mel_scales import broadcast, mean_by_group


class AcousticContext(nn.Module):
    def __init__(self, channels, width, by_phone):
        super().__init__()
        self.by_phone = by_phone
        self.reduce = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, width))
        self.local = nn.Conv1d(width, width, kernel_size=3, padding=1, groups=width)
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.output = nn.Linear(width, channels)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def groups(self, frames, valid):
        if self.by_phone:
            phase, duration = frames[..., -1], frames[..., -2]
            first = (phase < -1+2/(7*duration.exp())) & valid
            return (first.cumsum(1)-1).clamp_min(0)
        return torch.arange(frames.shape[1], device=frames.device)[None].expand_as(valid)//6

    def forward(self, hidden, frames, valid):
        ids = self.groups(frames, valid)
        pooled, count = mean_by_group(self.reduce(hidden).float(), ids, valid)
        length = int(ids.max())+1
        active = count[:, :length] > 0
        z = pooled[:, :length]
        z = z+self.local(z.transpose(1, 2)).transpose(1, 2)
        z = self.norm(z)
        attended = self.attention(z, z, z, key_padding_mask=~active, need_weights=False)[0]
        correction = .5*self.output(z+attended).tanh()
        return hidden+broadcast(correction, ids)*valid[..., None]
