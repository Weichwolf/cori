# SPDX-License-Identifier: GPL-3.0-only
"""Redistribute word pitch within each voice in mixed sentences."""

import torch
from torch import nn


def inputs(rows, base, offset, lengths, first):
    pitch = base[:, 1:3]+offset[:, None]
    valid = base[:, 3:] >= 2
    start = 0
    for i, n in enumerate(lengths):
        s = slice(start, start+n)
        idx = torch.arange(n, device=rows.device)
        pos = idx/max(1, n-1)
        role = torch.full_like(pos, bool(first) != bool(i%2))
        mean = (pitch[s]*valid[s]).sum()/valid[s].sum().clamp_min(1)
        rel = (pitch[s]-mean)*valid[s]
        local = torch.stack([role, pos, idx == 0, idx == n-1, role*pos,
                             pos.new_full((n,), n/10), offset[s], base[s, 0]/200], 1)
        yield torch.cat([local, rel, valid[s], rows[s]], 1)
        start += n
    if start != len(rows):
        raise ValueError("Unexpected contour length")


def network(size, width):
    model = nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Dropout(.2),
                          nn.Linear(width, 1), nn.Tanh())
    nn.init.zeros_(model[-2].weight)
    nn.init.zeros_(model[-2].bias)
    return model


def centered(model, x):
    weight = x[..., 10:12].sum(-1)
    raw = model(x).squeeze(-1)
    mean = (raw*weight).sum(-1, keepdim=True)/weight.sum(-1, keepdim=True).clamp_min(1)
    return .35*(raw-mean)*(weight > 0)


def predict(rows, base, offset, lengths, first, config):
    size = config["size"]
    parts = list(inputs(rows, base, offset, lengths, first))
    x = nn.utils.rnn.pad_sequence(parts, batch_first=True)[..., :size]
    net = network(size, config["width"]).to(rows.device).eval()
    outputs = []
    for state in config["states"]:
        net.load_state_dict(state)
        outputs.append(centered(net, x))
    result = torch.stack(outputs).mean(0)
    return torch.cat([part[:n] for part, n in zip(result, lengths, strict=True)])
