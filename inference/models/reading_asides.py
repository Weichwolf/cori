# SPDX-License-Identifier: GPL-3.0-only
"""Time a short comma-bounded unit and its two neighbouring words together."""

from collections import defaultdict

import torch
from torch import nn

from inference.models.reading_joins import HOP


def windows(parts):
    """Yield both boundary indices and a common key for each speech or gap slot."""
    offset = 0
    for j, (words, mark) in enumerate(parts):
        if (j and j+1 < len(parts) and parts[j-1][1] == mark == ","
                and 1 <= len(words) <= 4):
            end = offset+len(words)
            # Even keys encode speech, odd keys encode the following gap.
            inside = [2*k for k in range(offset, end)]
            keys = [2*offset-2, 2*offset-1, *inside, *([-1]*(4-len(words))), 2*end-1, 2*end]
            yield j-1, j, keys
        offset += len(words)


def sharing(keys):
    """A word can be inside a window and on the edges of both neighbours."""
    locations = defaultdict(list)
    for i, row in enumerate(keys):
        for j, key in enumerate(row):
            if key >= 0:
                locations[key].append(8*i+j)
    out = [[-1]*3 for _ in range(8*len(keys))]
    for slots in locations.values():
        if len(slots) > 3:
            raise ValueError("Repeated timing slot")
        for k in slots:
            out[k][:len(slots)] = slots
    return torch.tensor(out).reshape(len(keys), 8, 3)


def merge(values, slots):
    mask = slots >= 0
    return (values.flatten()[slots]*mask).sum(-1)/mask.sum(-1).clamp_min(1)


class Aside(nn.Module):
    def __init__(self, size, width=48):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Dropout(.25))
        self.head = nn.Sequential(nn.Linear(2*width+16, width), nn.SiLU(), nn.Linear(width, 8))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, base, phones):
        context = self.project(x).flatten(1)
        return self.head(torch.cat([context, base/200, phones/4], 1))


def correct(raw, base, phones, slots, mode):
    gap = phones < 0
    speech = torch.maximum(base*(.35*raw.tanh()).exp(), 2*HOP*phones)
    pause = base if mode == "speech" else (base+150*raw.tanh()).clamp_min(0)
    merged = merge(torch.where(gap, pause, speech), slots)
    return merged+((merged/HOP).round()*HOP-merged).detach()


@torch.inference_mode()
def adjust(text, phones, counts, silence, internal, config):
    import numpy as np
    from inference.models.reading_prominence import allocate
    from inference.models.reading_punctuation import boundaries, clauses, features, sentence_pair

    parts = list(clauses(text, complete=True))
    selected = list(windows(parts))
    if not selected:
        return counts
    rows = list(boundaries(text))
    words = np.cumsum(phones[:, 7].astype(int))-1
    spans = {}
    indices, keys = [], []
    for a, b, ids in selected:
        indices.extend([a, b])
        keys.append(ids)
        for j, k in ((a, ids[1]), (b, ids[6])):
            pause = internal[j]
            if phones[pause, 2] != silence or words[pause] != k//2:
                raise ValueError("Comma position mismatch")
            spans[k] = np.array([pause])
        for k in ids:
            if k >= 0 and k not in spans:
                spans[k] = np.flatnonzero((words == k//2) & (phones[:, 2] != silence))
                if not len(spans[k]):
                    raise ValueError("Missing word at comma")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = features([rows[j][2] for j in indices], [sentence_pair(parts, j) for j in indices], device)
    x = x.cpu().reshape(len(keys), 2, -1)
    base = torch.tensor([[counts[spans[k]].sum() if k >= 0 else 0 for k in row] for row in keys])*HOP
    sizes = torch.tensor([[0 if k < 0 else -1 if k%2 else len(spans[k]) for k in row]
                          for row in keys], dtype=torch.float32)
    net = Aside(config["size"]).eval()
    predictions = []
    for weights in config["states"]:
        net.load_state_dict(weights)
        predictions.append(net(x, base, sizes))
    budgets = correct(torch.stack(predictions).mean(0), base, sizes, sharing(keys), config["mode"])
    targets = dict(zip((k for row in keys for k in row), (budgets/HOP).round().long().flatten().tolist(), strict=True))
    result = counts.copy()
    for k, idx in spans.items():
        if k%2:
            result[idx] = targets[k]
        elif targets[k] != counts[idx].sum():
            result[idx] = allocate(counts[idx], targets[k])
    return result
