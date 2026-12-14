# SPDX-License-Identifier: GPL-3.0-only
"""Adjust the first comma of a sentence using the reader's gap distribution."""

import torch
from torch import nn

from inference.models.reading_gaps import median


def cues(words, flags, vocabulary):
    a, b = flags
    return [len(words) == n for n in range(1, 5)]+[a, b, a != b]+[words[0] == w for w in vocabulary]


def inputs(prob, local, context=None):
    fields = [prob.cumsum(-1), local]
    if context is not None:
        fields.append(context)
    return torch.cat(fields, -1)


def network(size, width):
    model = nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Dropout(.25), nn.Linear(width, 1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


def corrected(base, delta):
    return (base+180*delta.flatten().tanh()).clamp_min(0)


def adjust(text, parts, rows, x, prob, config, inside=False):
    from inference.models.reading_dialogue import quoted
    flags, _ = quoted(text, inside)
    indices, values = [], []
    for j, (i, mark, _) in enumerate(rows):
        left = parts[j][0]
        if mark == "," and len(left) <= 4 and (not j or parts[j-1][1] in (".", "!", "?")):
            indices.append(j)
            values.append(cues(left, flags[i-1:i+1], config["vocabulary"]))
    base = median(prob)
    if indices:
        selected = inputs(prob[indices], x.new_tensor(values), x[indices] if config["context"] else None)
        net = network(selected.shape[1], config["width"]).eval()
        deltas = []
        for state in config["states"]:
            net.load_state_dict(state)
            deltas.append(net(selected))
        base[indices] = corrected(base[indices], torch.stack(deltas).mean(0))
    return base
