# SPDX-License-Identifier: GPL-3.0-only
"""Apply a bounded final pitch correction with a fixed phone clock."""

import math
import torch
from torch import nn

from inference.models.reading_melody import bands

CENTS = 240/math.log(2)


def features(pitch, prob, valid):
    return torch.cat((bands(pitch, prob*valid), pitch.unsqueeze(-1), prob.unsqueeze(-1)), -1)


def network(width):
    head = nn.Linear(width or 6, 1)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    layers = [nn.Linear(6, width), nn.SiLU()] if width else []
    return nn.Sequential(*layers, head, nn.Tanh())


def attach(net, config):
    models = nn.ModuleList()
    for weights in config["states"]:
        model = network(config["width"])
        model.load_state_dict(weights)
        models.append(model)
    net.response = models


def adjust(models, pitch, prob, valid):
    x = features(pitch, prob, valid)
    shift = torch.stack([m(x).squeeze(-1) for m in models]).mean(0)
    return pitch+shift*(100/CENTS)*valid
