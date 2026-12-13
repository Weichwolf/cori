# SPDX-License-Identifier: GPL-3.0-only
"""Sentence residuals for word duration, two pitch anchors and relative level."""

import numpy as np
import torch
from torch import nn

from inference.frontend.clauses import WIDTH, clauses


def lengths(text):
    result = []
    previous = ""
    for words, mark in clauses(text, complete=True):
        if not previous or previous in ".!?":
            result.append(0)
        result[-1] += len(words)
        previous = mark
    return result


class Head(nn.Module):
    def __init__(self, width, outputs):
        super().__init__()
        self.embed = nn.Linear(WIDTH+4, width)
        self.context = nn.TransformerEncoderLayer(width, 4, 2*width, dropout=.15,
                                                  batch_first=True, norm_first=True)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, outputs))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, x, valid):
        h = self.context(self.embed(x), src_key_padding_mask=~valid)
        return self.output(h).tanh()*valid[..., None]


class Coordination(nn.Module):
    def __init__(self, shared):
        super().__init__()
        self.heads = nn.ModuleList([Head(60, 4)] if shared else [Head(32, n) for n in (1, 2, 1)])

    def forward(self, x, valid):
        return torch.cat([head(x, valid) for head in self.heads], -1)


@torch.inference_mode()
def predict(text, x, config):
    size = lengths(text)
    if sum(size) != len(x):
        raise ValueError("Inconsistent sentence clock")
    padded = nn.utils.rnn.pad_sequence(x.split(size), batch_first=True)
    valid = torch.arange(padded.shape[1])[None] < torch.tensor(size)[:, None]
    model = Coordination(config["shared"]).eval()
    scores = []
    for weights in config["states"]:
        model.load_state_dict(weights)
        scores.append(model(padded, valid)[valid])
    return torch.stack(scores).mean(0).numpy()*np.array(config["scale"], dtype=np.float32)
