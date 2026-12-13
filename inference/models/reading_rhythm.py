# SPDX-License-Identifier: GPL-3.0-only
"""Sentence mixtures with shared or independent duration and pitch choices."""

import torch
from torch import nn

from inference.models.reading_prominence import SentencePitch
from inference.models.reading_mixture import choose


def expected(outputs):
    mean, _, time, pitch = outputs
    return torch.cat([choose(mean[..., :1], time, "mean"),
                      choose(mean[..., 1:], pitch, "mean")], dim=-1)


class Rhythm(SentencePitch):
    def __init__(self, width, depth, components, separate=False, playback=False):
        super().__init__(width, depth, conditioned=True)
        self.separate = separate
        self.playback = playback
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 8*components))
        nn.init.normal_(self.head[-1].weight, std=.008)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, valid):
        raw = self.head(self.encode(x, valid)).reshape(*valid.shape, -1, 8).transpose(1, 2)
        mask = valid[:, None, :, None]
        logits = (raw[..., :2]*mask).sum(2)/mask.sum(2).clamp_min(1)
        time, pitch = logits.unbind(-1)
        if not self.separate:
            time = pitch = logits.mean(-1)
        outputs = (raw[..., 2:5].tanh()*mask, .15+nn.functional.softplus(raw[..., 5:]), time, pitch)
        return expected(outputs) if self.playback else outputs
