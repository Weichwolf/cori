# SPDX-License-Identifier: GPL-3.0-only
"""Coordinate word timing, pitch movement and energy at predicted pauses."""

import numpy as np
import torch
from torch import nn

from control_clause import WIDTH, clauses, word_features
from vocoder import STEP, RATE


def features(text, gaps):
    """Use only the predicted internal gaps, in mel frames after each word."""
    parts = []
    previous = ""
    for words, mark in clauses(text, complete=True):
        parts.append(word_features(words, mark, previous))
        previous = mark
    words = np.concatenate(parts)
    if len(words) != len(gaps):
        raise ValueError("Inconsistent cadence clock")
    after = np.asarray(gaps, dtype=float)*STEP/RATE
    after[-1] = 0
    before = np.r_[0., after[:-1]]
    context = np.column_stack([before, after]).clip(0, 1)
    return np.column_stack([words, context, context >= .12]).astype(np.float32)


class Cadence(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(WIDTH+4, width), nn.SiLU(), nn.Linear(width, 4))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        active = x[..., -2:].amax(-1, keepdim=True)
        return self.layers(x).tanh()*active


@torch.inference_mode()
def predict(text, gaps, config):
    x = torch.from_numpy(features(text, gaps))
    net = Cadence(config["width"]).eval()
    values = []
    for state in config["states"]:
        net.load_state_dict(state)
        values.append(net(x))
    result = torch.stack(values).mean(0)*x.new_tensor(config["scale"])
    if config.get("ending"):
        result *= x[:, -1:]
    return result.numpy()


def adjust(text, phones, counts, silence, config):
    from reading_prominence import apply
    words = np.cumsum(phones[:, 7].astype(int))-1
    pause = (words >= 0) & (phones[:, 2] == silence)
    gaps = np.bincount(words[pause], weights=counts[pause], minlength=words[-1]+1)
    changes = predict(text, gaps, config)
    return apply(phones, counts, silence, changes[:, :3], "both" if config["scale"][0] else "pitch")


def gain(text, frames, config):
    first = frames[:, -1] < -1+2/(7*np.exp(frames[:, -2]))
    words = np.cumsum(first & (frames[:, 7] == 1))-1
    pause = (words >= 0) & (frames[:, 2] == config["silence"])
    gaps = np.bincount(words[pause], minlength=words[-1]+1)
    db = predict(text, gaps, config)[:, 3]*4
    return np.repeat(np.where((words >= 0) & ~pause, db[words], 0.), STEP)
