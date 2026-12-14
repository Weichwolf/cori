# SPDX-License-Identifier: GPL-3.0-only
"""Predict a shared pitch offset for each uninterrupted stretch of a voice."""

from itertools import groupby

import torch
from torch import nn

from inference.models.reading_dialogue import quoted


def features(rows, base, offset, flags):
    if len(flags) != len(rows):
        raise ValueError("Quotation state differs from the word clock")
    pitch = base[:, 1:3]+offset[:, None]
    voiced = base[:, 3:] >= 2
    lengths = [len(list(group)) for _, group in groupby(flags)]
    result = []
    start = 0
    for n in lengths:
        region = slice(start, start+n)
        valid = voiced[region]
        mean = (pitch[region]*valid).sum()/valid.sum().clamp_min(1)
        role = rows.new_tensor([flags[start], start == 0, start+n == len(rows), n/10,
                                len(rows)/20, sum(flags)/len(rows)])
        result.append(torch.cat((role, mean[None], rows[region].mean(0))))
        start += n
    return torch.stack(result), lengths


def network(size, width):
    net = nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Dropout(.25), nn.Linear(width, 1), nn.Tanh())
    nn.init.zeros_(net[-2].weight)
    nn.init.zeros_(net[-2].bias)
    return net


def adjust(rows, base, offsets, lengths, text, inside, config):
    flags, _ = quoted(text, inside)
    if len(flags) != len(rows) or sum(lengths) != len(rows):
        raise ValueError("Unexpected turn length")
    result = offsets.clone()
    start = 0
    net = network(config["size"], config["width"]).to(rows.device).eval()
    for length in lengths:
        section = slice(start, start+length)
        q = flags[section]
        if any(q) and not all(q):
            x, sizes = features(rows[section], base[section], offsets[section], q)
            values = []
            for weights in config["states"]:
                net.load_state_dict(weights)
                values.append(net(x[:, :config["size"]]).flatten())
            shift = .8*torch.stack(values).mean(0)
            result[section] += torch.repeat_interleave(shift, shift.new_tensor(sizes, dtype=torch.long),
                                                      output_size=length)
        start += length
    return result
