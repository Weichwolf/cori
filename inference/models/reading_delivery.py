# SPDX-License-Identifier: GPL-3.0-only
"""Predict coordinated changes to the delivery of a speaker turn."""

import numpy as np
import torch
from torch import nn

from inference.models.reading_style import CUES, regions
from inference.models.vocoder import STEP, RATE

SCALES = np.array([150., 150., .12, 3., 3., 8.])


def context(rows, neighbours):
    x = torch.tensor([c for _, _, c in rows], dtype=torch.float32)
    if not neighbours:
        return x
    edge = torch.zeros_like(x[:1])
    return torch.cat([x, torch.cat([edge, x[:-1]]), torch.cat([x[1:], edge])], 1)


class Delivery(nn.Module):
    def __init__(self, neighbours, separate, width):
        super().__init__()
        self.separate = separate
        inputs = CUES*(3 if neighbours else 1)
        self.hidden = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Dropout(.2))
        if separate:
            self.weight = nn.Parameter(torch.empty(6, width//6))
            nn.init.xavier_uniform_(self.weight)
            self.bias = nn.Parameter(torch.zeros(6))
        else:
            self.output = nn.Linear(width, 6)

    def forward(self, x):
        h = self.hidden(x)
        if self.separate:
            return (h.reshape(len(x), 6, -1)*self.weight).sum(-1)+self.bias
        return self.output(h)


@torch.inference_mode()
def predict(text, inside, config):
    rows, _ = regions(text, inside)
    x = context(rows, config["args"]["neighbours"])
    with torch.random.fork_rng(devices=[]):
        model = Delivery(**config["args"]).eval()
    results = []
    for state in config["states"]:
        model.load_state_dict(state)
        results.append(model(x))
    values = torch.stack(results).mean(0).clamp(-1, 1).numpy()
    return rows, values


def pause_mask(active, hop, rate):
    """Keep the interior of pauses at least 240 ms long."""
    edges = np.flatnonzero(np.diff(np.r_[True, active, True]))
    keep = np.zeros(len(active), bool)
    margin = round(.07*rate/hop)
    for a, b in edges.reshape(-1, 2):
        if (b-a)*hop >= .24*rate:
            keep[a+margin:b-margin] = True
    return keep


def gains(rows, values, words, active):
    result = np.zeros(len(words), np.float32)
    quiet = pause_mask(active, STEP, RATE)
    for (a, b, _), (_, _, _, _, level, air) in zip(rows, values*SCALES, strict=True):
        turn = (words >= a) & (words < b)
        result[turn & active] = level
        result[turn & quiet] = air
    return result
