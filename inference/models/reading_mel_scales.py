# SPDX-License-Identifier: GPL-3.0-only
"""Optional word-to-phone-to-frame spectral corrections on a fixed phone clock."""

import torch
from torch import nn


def speech_groups(frames, valid, silence):
    phase = frames[..., -1]
    first = phase < -1+2/(7*frames[..., -2].exp())
    starts = first & valid
    phones = starts.cumsum(1)-1
    words = (starts & (frames[..., 7] == 1)).cumsum(1)-1
    speech = valid & (frames[..., 2] != silence) & (words >= 0)
    return words.clamp_min(0), phones.clamp_min(0), speech


def mean_by_group(values, groups, mask):
    indices = groups[..., None].expand_as(values)
    counts = values.new_zeros(groups.shape).scatter_add_(1, groups, mask.to(values.dtype))
    sums = torch.zeros_like(values).scatter_add_(1, indices, values*mask[..., None])
    return sums/counts.clamp_min(1.)[..., None], counts


def broadcast(values, groups):
    return values.gather(1, groups[..., None].expand(-1, -1, values.shape[-1]))


def pooled(values, groups, mask):
    return broadcast(mean_by_group(values, groups, mask)[0], groups)


class MelScales(nn.Module):
    def __init__(self, input_width, width, silence, hierarchic=False, limit=.8, *, output_width=80):
        super().__init__()
        self.silence = silence
        self.hierarchic = hierarchic
        self.limit = limit
        self.features = nn.Sequential(nn.LayerNorm(input_width), nn.Linear(input_width, width), nn.SiLU())
        self.word = nn.Linear(width, 80)
        self.phone = nn.Sequential(nn.Linear(width+80, width), nn.SiLU(), nn.Linear(width, 80))
        self.frame = nn.Sequential(nn.Linear(width+160, width), nn.SiLU(), nn.Linear(width, output_width))
        for head in (self.word, self.phone[-1], self.frame[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def correction(self, hidden, mel, words, phones, speech):
        features = self.features(hidden)
        if self.hierarchic:
            word = pooled(mel, words, speech)+self.word(pooled(features, words, speech))
            phone_input = torch.cat((pooled(features, phones, speech), word), -1)
            phone = pooled(mel, phones, speech)+self.phone(phone_input)
        else:
            word = mel+self.word(features)
            phone = mel+self.phone(torch.cat((features, word), -1))
        delta = self.frame(torch.cat((features, word, phone), -1))
        return self.limit*delta.tanh()*speech[..., None], word, phone

    def predictions(self, hidden, mel, words, phones, speech):
        delta, word, phone = self.correction(hidden, mel, words, phones, speech)
        return mel+delta, word, phone

    def forward(self, hidden, mel, frames, valid):
        words, phones, speech = speech_groups(frames, valid, self.silence)
        return self.predictions(hidden, mel, words, phones, speech)[0]


class DecoderMelScales(MelScales):
    """Condition the frozen acoustic decoder through a hidden-state correction."""

    def __init__(self, input_width, width, silence, hierarchic=False, limit=.25):
        super().__init__(input_width, width, silence, hierarchic, limit, output_width=input_width)

    def conditioned(self, hidden, mel, frames, valid):
        words, phones, speech = speech_groups(frames, valid, self.silence)
        delta, word, phone = self.correction(hidden, mel, words, phones, speech)
        return hidden+delta, word, phone
