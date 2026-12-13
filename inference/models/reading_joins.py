# SPDX-License-Identifier: GPL-3.0-only
"""Joint timing of words and printed gaps at internal commas."""

import torch
from torch import nn
from inference.models.reading_punctuation import network, median
from inference.models.vocoder import STEP, RATE

HOP = 1000*STEP/RATE


def baseline(x, config):
    if not config.get("sentence") or "prior" in config:
        raise ValueError("Expected the sentence punctuation reader")
    net = network(config["size"], config["width"]).eval()
    estimates = []
    for weights in config["states"]:
        net.load_state_dict(weights)
        estimates.append(net(x[:, :config["size"]]).softmax(-1))
    return median(torch.stack(estimates).mean(0))


class Joins(nn.Module):
    def __init__(self, size, width=64):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Dropout(.25))
        self.duration = nn.Linear(width+5, 4)
        nn.init.zeros_(self.duration.weight)
        nn.init.zeros_(self.duration.bias)

    def forward(self, x, clock, phones):
        h = self.project(x)
        return self.duration(torch.cat([h, clock/200, phones/4], 1))


def combine(values, links):
    """Average the two predictions for a one-word clause between commas."""
    first, gap, last = values.unbind(1)
    shared = (first+last.roll(1))*.5
    return torch.stack([torch.where(links, shared, first), gap,
                        torch.where(links.roll(-1), shared.roll(-1), last)], 1)


def corrected(raw, clock, phones, links, mode):
    left, gap, right, logit = raw.unbind(1)
    shift = torch.stack([left, right], 1).tanh()*.32
    words = clock[:, ::2]
    if mode != "gap":
        words = torch.maximum(words*shift.exp(), phones*(2*HOP))
    ms = (clock[:, 1]+180*gap.tanh()).clamp_min(0)
    if mode == "gate":
        # A separate classifier can only shorten a predicted pause.
        ms = clock[:, 1]
        strength = (2*logit.sigmoid()-.5).clamp(0, 1)
        ms = ms-strength*(ms-20).relu()
    if mode == "flow":
        ms = ms*(1-torch.sigmoid(logit)) + 20*torch.sigmoid(logit)
    merged = combine(torch.stack([words[:, 0], ms, words[:, 1]], 1), links)
    snapped = (merged/HOP).round()*HOP
    return merged+(snapped-merged).detach()


@torch.inference_mode()
def adjust(text, phones, counts, silence, internal, config):
    import numpy as np
    from inference.models.reading_prominence import allocate
    from inference.models.reading_punctuation import boundaries, clauses, features, sentence_pair

    parts = list(clauses(text, complete=True))
    selected = [(j, i, row, pause) for j, ((i, mark, row), pause) in
                enumerate(zip(boundaries(text), internal, strict=True)) if mark == ","]
    if not selected:
        return counts
    words = np.cumsum(phones[:, 7].astype(int))-1
    speech = phones[:, 2] != silence
    spans, clock, sizes, links = {}, [], [], []
    previous = None
    for _, i, _, pause in selected:
        if speech[pause] or words[pause] != i-1:
            raise ValueError("Comma is not aligned to its preceding word")
        for k in (i-1, i):
            if k not in spans:
                spans[k] = np.flatnonzero(speech & (words == k))
        a, b = spans[i-1], spans[i]
        clock.append([counts[a].sum(), counts[pause], counts[b].sum()])
        sizes.append([len(a), len(b)])
        links.append(previous == i-1)
        previous = i
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = features([r[2] for r in selected], [sentence_pair(parts, r[0]) for r in selected], device).cpu()
    base = torch.tensor(clock, dtype=torch.float32)*HOP
    sizes = torch.tensor(sizes, dtype=torch.float32)
    model = Connection if "threshold" in config else Joins
    net = model(config["size"]).eval()
    predictions = []
    for weights in config["states"]:
        net.load_state_dict(weights)
        predictions.append(net(x, base, sizes))
    raw = torch.stack(predictions).mean(0)
    if "threshold" in config:
        values = connected(raw, base, sizes, torch.tensor(links), config["mode"], config["threshold"])
    else:
        values = corrected(raw, base, sizes, torch.tensor(links), config["mode"])
    result = counts.copy()
    for (_, i, _, pause), (left, gap, right) in zip(selected, (values/HOP).round().long().tolist(), strict=True):
        result[pause] = gap
        for k, target in ((i-1, left), (i, right)):
            idx = spans[k]
            if target != counts[idx].sum():
                result[idx] = allocate(counts[idx], target)
    return result


class Connection(nn.Module):
    """Predict linkage from text, with separate duration budgets for each reading."""

    def __init__(self, size):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(size, 96), nn.SiLU(), nn.Dropout(.25))
        self.edge = nn.Linear(96, 4)
        self.timing = nn.Linear(101, 5)
        nn.init.zeros_(self.timing.weight)
        nn.init.zeros_(self.timing.bias)

    def forward(self, x, clock, phones):
        h = self.project(x)
        timing = self.timing(torch.cat([h, clock/200, phones/4], 1))
        return torch.cat([timing, self.edge(h)], 1)


def connected(raw, clock, phones, links, mode, threshold=.5, teacher=None):
    """Choose both word budgets together. Only fitting may supply the true class."""
    choose = raw[:, 5].sigmoid() >= threshold if teacher is None else teacher
    gap = (clock[:, 1]+150*raw[:, 4].tanh()).clamp_min(0)
    if mode == "continuous":
        choose = torch.zeros_like(choose)
    if mode == "guarded":
        choose = choose & (clock[:, 1] < 200)
    delta = torch.where(choose[:, None], raw[:, 2:4], raw[:, :2])
    words = torch.maximum(clock[:, ::2]*(.4*delta.tanh()).exp(), phones*(2*HOP))
    gap = gap.masked_fill(choose, 0)
    values = combine(torch.stack([words[:, 0], gap, words[:, 1]], 1), links)
    return values+((values/HOP).round()*HOP-values).detach()
