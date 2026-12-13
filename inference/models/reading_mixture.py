# SPDX-License-Identifier: GPL-3.0-only
"""One latent choice per sentence, with a pair of pitch targets per word."""

import torch
from torch import nn
from inference.models.reading_prominence import SentencePitch


def choose(means, logits, choice):
    if choice == "mean":
        return (means*logits.softmax(1)[:, :, None, None]).sum(1)
    if choice not in ("top", "second"):
        raise ValueError("Unknown trajectory selection")
    rank = int(choice == "second")
    index = logits.argsort(dim=1, descending=True, stable=True)[:, rank]
    return means[torch.arange(len(index), device=index.device), index]


class Trajectories(SentencePitch):
    def __init__(self, width, depth, components, choice=None):
        super().__init__(width, depth, conditioned=True)
        self.choice = choice
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 5*components))
        nn.init.normal_(self.head[-1].weight, std=.008)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, valid):
        output = self.head(self.encode(x, valid))
        y = output.reshape(*valid.shape, -1, 5).transpose(1, 2)
        mask = valid[:, None, :]
        logits = (y[..., 0]*mask).sum(2)/mask.sum(2).clamp_min(1)
        means = y[..., 1:3].tanh()*mask[..., None]
        if self.choice is None:
            # Unit scale is 0.5 in the reader's 5 log(F0/194) coordinates.
            sigma = .15+torch.nn.functional.softplus(y[..., 3:5])
            return means, sigma, logits
        return torch.nn.functional.pad(choose(means, logits, self.choice), (1, 0))
