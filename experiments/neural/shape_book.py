#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Cluster supported pitch deviations independently of clause register."""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.code_teacher import indices
from inference.models.reading_shape import basis, WIDTH


def cluster(values, weights, seed, size=32):
    """Masked Lloyd iterations on the training clauses only."""
    torch.manual_seed(seed)
    pool = values[weights.sum(1) >= 6]
    book = pool[torch.randperm(len(pool), device=pool.device)[:size]]
    for _ in range(30):
        codes = nearest(values, weights, book)
        assignment = F.one_hot(codes, size).float().T
        count = assignment @ weights
        updated = (assignment @ (values*weights))/count.clamp_min(.001)
        book = torch.where(count > 0, updated, book)
    return book


def nearest(values, weights, book):
    return (weights @ book.square().T-2*(values*weights) @ book.T).argmin(1)


def encode(data, seed):
    train, inner = indices(data)
    rows, position = data["rows"].cuda(), data["x"][:, WIDTH-6].cuda()
    labels = torch.full((len(rows),), -1, device=rows.device, dtype=torch.long)
    book = None
    for ids in (train, inner):
        y = rows[ids]
        mask = (y[..., 3:5] >= 2) & (y[..., 8:10] >= 2) & (ids >= 0)[..., None]
        target = 2*(y[..., 6:8]-y[..., 1:3])
        mean = (target*mask).sum((1, 2), keepdim=True)/mask.sum((1, 2), keepdim=True).clamp_min(1)
        delta = (target-mean).clamp(-1, 1)
        grid = basis(position[ids]).transpose(1, 2)
        count = grid @ mask.float()
        values = ((grid @ (delta*mask))/count.clamp_min(.001)).flatten(1)
        weights = count.clamp_max(1).flatten(1)
        if book is None:
            book = cluster(values, weights, seed)
        code = nearest(values, weights, book)
        keep = (ids >= 0) & (mask.sum((1, 2))[:, None] >= 2)
        labels[ids[keep]] = code[:, None].expand_as(ids)[keep]
    return book.view(-1, 8, 2), labels
