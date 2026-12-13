# SPDX-License-Identifier: GPL-3.0-only
"""Coordinate phrase pace and local speech durations on the predicted phone clock."""

import numpy as np
import torch
from torch import nn

from inference.frontend.clauses import WIDTH, STRESS_WIDTH, clauses
from inference.models.reading_prominence import allocate, retime


def features(phones, counts):
    """Summarise speech phones only. Counts are generated mel frames."""
    start = np.flatnonzero(phones[:, 7])
    if not len(start) or start[0] or len(phones) != len(counts) or np.any(counts < 2):
        raise ValueError("Invalid predicted speech spans")
    end = np.r_[start[1:], len(phones)]
    n = end-start
    stress = phones[:, 10+WIDTH:10+WIDTH+STRESS_WIDTH]
    vowel = stress[:, 3]
    total = np.add.reduceat(counts, start)
    clock = np.column_stack([np.log(total/18), np.log(total/n/6),
                             counts[start]/10, counts[end-1]/10,
                             np.maximum.reduceat(counts, start)/10,
                             np.minimum.reduceat(counts, start)/10,
                             np.add.reduceat(vowel*counts, start)/total,
                             np.add.reduceat(stress[:, 8]*counts, start)/total])
    words = np.column_stack([phones[start, 10:10+WIDTH], n/5, stress[start, 6:8], clock])
    return words.astype(np.float32), total, n


def budget(frames, n, shift, valid):
    """Preserve each integer phrase length with two frames reserved per phone."""
    minimum = 2*n*valid
    spare = (frames*valid-minimum).sum(1, keepdim=True)
    desired = (frames*shift.exp()-minimum).clamp_min(0)*valid
    total = desired.sum(1, keepdim=True)
    desired = torch.where(total > 0, desired, frames*valid-minimum)
    quota = desired*(spare/desired.sum(1, keepdim=True).clamp_min(1e-6))
    whole = quota.floor()
    remainder = spare-whole.sum(1, keepdim=True)
    fractions = (quota-whole).masked_fill(~valid, -1)
    order = fractions.argsort(dim=1, descending=True, stable=True)
    return minimum+whole+(order.argsort(1) < remainder)


class Pace(nn.Module):
    def __init__(self, mode, width=64):
        super().__init__()
        self.mode = mode
        self.front = nn.Sequential(nn.Linear(WIDTH+11, width), nn.SiLU())
        self.context = nn.Linear(768, width) if mode == "semantic" else None
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Dropout(.2),
                                                   nn.Linear(width, width)) for _ in range(2))
        self.filters = nn.ModuleList(nn.Conv1d(width, width, 3, padding=d, dilation=d) for d in (1, 2))
        self.out = nn.Linear(width, 2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, valid, frames):
        fields = x[..., :WIDTH+11]
        if self.mode == "lexical":
            fields = nn.functional.pad(fields[..., :-8], (0, 8))
        h = self.front(fields)
        if self.context is not None:
            h = h+self.context(x[..., WIDTH+11:])
        for block, conv in zip(self.blocks, self.filters):
            t = (block(h)*valid[..., None]).transpose(1, 2)
            h = h+nn.functional.silu(conv(t).transpose(1, 2))
        local, pace = self.out(h).unbind(-1)
        shift = .2*local.tanh()
        if self.mode in ("phrase", "semantic", "fixed"):
            shared = .15*((pace*valid).sum(1)/valid.sum(1)).tanh()
            if self.mode == "fixed":
                shared = torch.zeros_like(shared)
            # Remove the effect of the word offsets on total phrase length.
            weights = frames*valid
            ratio = (weights*shift.exp()).sum(1)/weights.sum(1)
            shift = shift+(shared-ratio.log())[:, None]
        return shift.clamp(-.30, .30)*valid


@torch.inference_mode()
def adjust(text, phones, counts, silence, config):
    speech = phones[:, 2] != silence
    parts = list(clauses(text, complete=True))
    sizes = [len(words) for words, _ in parts]
    x, frames, n = features(phones[speech], counts[speech])
    if sum(sizes) != len(n):
        raise ValueError("Inconsistent phrase lengths")
    rows = torch.from_numpy(x)
    if config["mode"] == "semantic":
        from inference.models.reading_semantics import vectors
        device = "cuda" if torch.cuda.is_available() else "cpu"
        rows = torch.cat([rows, .25*vectors(parts, device, all_words=True).cpu()], 1)

    def pad(t):
        return nn.utils.rnn.pad_sequence(t.split(sizes), batch_first=True)

    x = pad(rows)
    weight = pad(torch.tensor(frames, dtype=torch.float32))
    valid = weight > 0
    net = Pace(config["mode"]).eval()
    shifts = []
    for state in config["states"]:
        net.load_state_dict(state)
        shifts.append(net(x, valid, weight)[valid])
    shift = torch.stack(shifts).mean(0)
    result = counts.copy()
    groups = np.split(counts[speech], n.cumsum()[:-1])
    if config["mode"] == "fixed":
        totals = budget(weight, pad(torch.from_numpy(n)), pad(shift), valid)[valid].long().tolist()
        result[speech] = np.concatenate([allocate(g, t) for g, t in zip(groups, totals, strict=True)])
    else:
        result[speech] = np.concatenate([retime(g, d) for g, d in zip(groups, shift.numpy(), strict=True)])
    return result
