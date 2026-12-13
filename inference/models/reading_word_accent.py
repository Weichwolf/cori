# SPDX-License-Identifier: GPL-3.0-only
"""Predict bounded within-clause pitch changes on the existing reading clock."""

import numpy as np
import torch
from torch import nn

from inference.frontend.clauses import clauses
from inference.models.reading_prominence import WIDTH, SentencePitch, condition, inputs, sentence_lengths, summarize
from inference.models.reading_shape import membership
from inference.models.vocoder import RATE, STEP


class WordAccent(SentencePitch):
    def __init__(self, width=64, depth=1):
        super().__init__(width, depth, conditioned=True)
        self.head[-1] = nn.Linear(width, 1)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, valid):
        same = membership(x[..., WIDTH-5], valid)
        support = valid & (x[..., -2:] > 0).any(-1)
        raw = self.head(self.encode(x, valid)).squeeze(-1).tanh()
        mean = (same.float() @ (raw*support)[..., None]).squeeze(-1)
        mean = mean/(same & support[:, None, :]).sum(-1).clamp_min(1)
        return .18*(raw-mean)*support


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
    base = summarize(words, frames[:, 2] != silence, pitch[0].cpu().numpy(),
                     (voice[0] > 0).cpu().numpy(), 1000*STEP/RATE)
    base = torch.as_tensor(base, device=device, dtype=torch.float32)
    return condition(inputs(parts, base[:, 0], True, joined=True), base), base, words, lengths


@torch.inference_mode()
def adjust(net, frames, text, silence, config):
    rows, _, words, lengths = word_inputs(net, frames, text, silence)
    model = WordAccent().to(rows.device).eval()
    packed = nn.utils.rnn.pad_sequence(rows.split(lengths), batch_first=True)
    valid = torch.arange(packed.shape[1], device=rows.device) < rows.new_tensor(lengths)[:, None]
    predictions = []
    for state in config["states"]:
        model.load_state_dict(state)
        predictions.append(model(packed, valid)[valid])
    correction = torch.stack(predictions).mean(0).cpu().numpy()
    shift = np.where((frames[:, 2] != silence) & (words >= 0), correction[words], 0.)
    frames[:, -3] += np.convolve(np.pad(shift, 2), [.1, .2, .4, .2, .1], mode="valid")
    return frames
