# SPDX-License-Identifier: GPL-3.0-only
"""Predict a frame-synchronous correction to the single-reader mel decoder."""

import torch
from torch import nn


def nearest(z, centres):
    """Assign each of four interleaved subspaces to its nearest prototype."""
    x = z.unflatten(-1, (4, 4)).transpose(-2, -1)
    scores = 2*torch.einsum("...gd,gkd->...gk", x, centres)-centres.square().sum(-1)
    return scores.argmax(-1)


def lookup(ids, centres):
    groups = torch.arange(len(centres), device=ids.device)
    return centres[groups, ids].transpose(-2, -1).flatten(-2)


class Acoustic(nn.Module):
    def __init__(self, size, mode, width=128, *, limit=None):
        super().__init__()
        self.mode = mode
        self.limit = limit
        self.register_buffer("basis", torch.zeros(16, 80))
        self.register_buffer("centres", torch.zeros(4, 64, 4))
        self.project = nn.Linear(size, width)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv1d(width, 2*width, 3, dilation=d, padding=d), nn.GLU(1),
            nn.Dropout(.1), nn.Conv1d(width, width, 1)) for d in (1, 2, 4))
        self.output = nn.Linear(width, {"direct": 80, "latent": 16, "codes": 256}[mode])
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def predict(self, hidden, valid):
        h = self.project(hidden).transpose(1, 2)
        for block in self.blocks:
            h = h+block(h*valid[:, None])
        return self.output(h.transpose(1, 2)).float()

    def decode(self, raw, hard=False):
        if self.mode == "direct":
            return raw
        if self.mode == "codes":
            logits = raw.unflatten(-1, (4, 64))
            if hard:
                raw = lookup(logits.argmax(-1), self.centres)
            else:
                z = torch.einsum("...gk,gkd->...gd", logits.softmax(-1), self.centres)
                raw = z.transpose(-2, -1).flatten(-2)
        return raw @ self.basis

    def forward(self, hidden, mel, valid):
        correction = self.decode(self.predict(hidden, valid))
        if self.limit is not None:
            correction = self.limit*(correction/self.limit).tanh()
        return mel+correction*valid.unsqueeze(-1)


def release_gate(x, valid, stops, silence):
    """Restrict corrections to final oral stops with a two-frame crossfade."""
    final = (x[..., 8] > 0) | (x[..., 3] == silence)
    mask = torch.isin(x[..., 2].long(), stops) & final & valid
    kernel = x.new_tensor([1., 2., 3., 2., 1.]).view(1, 1, 5)/9
    weight = torch.nn.functional.conv1d(mask[:, None].to(x.dtype), kernel, padding=2)
    return weight.transpose(1, 2)*valid.unsqueeze(-1)


def shape_correction(delta, voice, mode):
    """Control how much of a predicted residual reaches voiced harmonics."""
    if mode == "half":
        return .5*delta
    if mode not in ("envelope", "protected"):
        raise ValueError("Unknown acoustic correction")
    smooth = torch.nn.functional.avg_pool1d(delta, 9, 1, 4, count_include_pad=False)
    if mode == "envelope":
        return smooth
    # Keep fine structure and overall level of the lowest voiced bands.
    ramp = torch.linspace(1., 0., delta.size(-1), device=delta.device, dtype=delta.dtype)
    broad = smooth-smooth.mean(-1, keepdim=True)
    return torch.lerp(delta, broad*(1-ramp), voice.sigmoid().unsqueeze(-1))
