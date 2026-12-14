# SPDX-License-Identifier: GPL-3.0-only
"""Predict bounded within-clause pitch changes on the existing reading clock."""

import numpy as np
import torch
from torch import nn

from inference.frontend.clauses import clauses
from inference.models.reading_prominence import (
    WIDTH, SentencePitch, condition, inputs, sentence_lengths, summarize, voiced_rank,
)
from inference.models.reading_shape import membership
from inference.models.vocoder import RATE, STEP


class WordAccent(SentencePitch):
    def __init__(self, width=64, depth=1, *, contour=False):
        super().__init__(width, depth, conditioned=True)
        self.contour = contour
        self.head[-1] = nn.Linear(width, 2 if contour else 1)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, valid):
        same = membership(x[..., WIDTH-5], valid)
        halves = x[..., -2:] > 0
        support = valid & halves.any(-1)
        outputs = self.head(self.encode(x, valid)).tanh()
        raw = outputs[..., 0]
        mean = (same.float() @ (raw*support)[..., None]).squeeze(-1)
        mean = mean/(same & support[:, None, :]).sum(-1).clamp_min(1)
        level = .18*(raw-mean)*support
        if not self.contour:
            return level
        slope = .14*outputs[..., 1]*valid*halves.all(-1)
        return torch.stack((level-slope, level+slope), -1)


def word_inputs(net, frames, text, silence):
    parts = []
    previous = ""
    for words, mark in clauses(text, complete=True):
        parts.append((words, mark, previous))
        previous = mark
    new = (frames[:, 7] == 1) & (frames[:, -1] < -1+2/(7*np.exp(frames[:, -2])))
    words = new.cumsum()-1
    lengths = sentence_lengths(parts)
    if sum(lengths) != words[-1]+1:
        raise ValueError("Accent word count differs from the phone clock")
    device = next(net.parameters()).device
    x = torch.as_tensor(frames, device=device)[None]
    valid = torch.ones(x.shape[:2], dtype=torch.bool, device=device)
    pitch, voice = net(x, valid, pitch_only=True)
    voiced = (voice[0] > 0).cpu().numpy()
    base = summarize(words, frames[:, 2] != silence, pitch[0].cpu().numpy(), voiced, 1000*STEP/RATE)
    base = torch.as_tensor(base, device=device, dtype=torch.float32)
    return condition(inputs(parts, base[:, 0], True, joined=True), base), base, words, lengths, voiced


def contour_shift(correction, words, speech, voiced):
    """Blend the two shifts around the midpoint of each word's voiced frames."""
    points = np.flatnonzero(speech & voiced & (words >= 0))
    weight = ((voiced_rank(words[points])-.38)/.24).clip(0, 1)
    offsets = np.searchsorted(words, np.arange(len(correction)+1))
    centers = np.searchsorted(points, offsets)
    shift = np.zeros(len(words), dtype=correction.dtype)
    for (left, right), (a, b), (early, late) in zip(
            zip(offsets, offsets[1:]), zip(centers, centers[1:]), correction, strict=True):
        blend = np.interp(np.arange(left, right), points[a:b], weight[a:b]) if b-a > 1 else .5
        shift[left:right] = early+(late-early)*blend
    return shift*speech


@torch.inference_mode()
def adjust(net, frames, text, silence, config):
    rows, _, words, lengths, voiced = word_inputs(net, frames, text, silence)
    model = WordAccent(contour=config.get("contour", False)).to(rows.device).eval()
    packed = nn.utils.rnn.pad_sequence(rows.split(lengths), batch_first=True)
    valid = torch.arange(packed.shape[1], device=rows.device) < rows.new_tensor(lengths)[:, None]
    predictions = []
    for state in config["states"]:
        model.load_state_dict(state)
        predictions.append(model(packed, valid)[valid])
    correction = torch.stack(predictions).mean(0).cpu().numpy()
    speech = frames[:, 2] != silence
    if model.contour:
        shift = contour_shift(correction, words, speech, voiced)
    else:
        shift = np.where(speech & (words >= 0), correction[words], 0.)
    frames[:, -3] += np.convolve(np.pad(shift, 2), [.1, .2, .4, .2, .1], mode="valid")
    return frames
