# SPDX-License-Identifier: GPL-3.0-only
"""Learn within-turn pitch changes on both voiced halves of each word."""

import torch
from torch import nn

from inference.models.reading_modes import describe, HINTS
from inference.models.reading_semantics import vectors

LIMIT = 24
WIDTH = HINTS+7


def inputs(batch, device):
    """Gather each word's first BERT piece while preserving context punctuation."""
    encoded = vectors([(tokens, "") for _, tokens, _, _ in batch], device, all_words=True)
    hints, indices, lengths = [], [], []
    offset = 0
    for flags, tokens, start, size in batch:
        positions = [i for i in range(start, start+size) if tokens[i][0].isalnum()
                     or tokens[i].startswith("'")]
        n = len(positions)
        lengths.append(n)
        for j, i in enumerate(positions):
            hints.append([*flags, j/max(n-1, 1), j == 0, j == n-1, j == 1, j == n-2,
                          min(12, len(tokens[i]))/12, tokens[i+1] == ","])
            indices.append(offset+i)
        offset += len(tokens)
    x = torch.tensor(hints, device=device, dtype=torch.float32)
    return torch.cat([x, .1*encoded[indices]], 1).split(lengths)


def centered(x, mask):
    total = (x*mask).sum((1, 2), keepdim=True)
    return (x-total/mask.sum((1, 2), keepdim=True).clamp_min(1))*mask


class Inflection(nn.Module):
    def __init__(self, width, semantic, depth):
        super().__init__()
        self.size = WIDTH+768*semantic
        self.project = nn.Sequential(nn.Linear(self.size, width), nn.SiLU(), nn.Dropout(.25))
        self.blocks = nn.ModuleList(nn.Conv1d(width, width, 3, padding=1) for _ in range(depth))
        self.out = nn.Linear(width, 2)

    def forward(self, x, valid):
        h = self.project(x[..., :self.size])*valid.unsqueeze(-1)
        for block in self.blocks:
            h = (h+torch.nn.functional.silu(block(h.transpose(1, 2)).transpose(1, 2)))*valid.unsqueeze(-1)
        return self.out(h)


def offsets(words, active, pitch, start, target):
    """Map centred half-word differences onto the reader's predicted voiced frames."""
    import numpy as np
    ids, source, destination = [], [], []
    for j, pair in enumerate(target, start):
        positions = np.flatnonzero(active & (words == j))
        for part, value in zip(np.array_split(positions, 2), pair, strict=True):
            if len(part) >= 2:
                ids.append(part.mean())
                source.append(pitch[part].mean())
                destination.append(value)
    result = np.zeros(len(words), np.float32)
    if len(ids) >= 2:
        delta = np.subtract(destination, source)
        delta -= delta.mean()
        delta *= min(1., 300/max(1., abs(delta).max()))
        region = active & (words >= start) & (words < start+len(target))
        result[region] = np.interp(np.flatnonzero(region), ids, delta)
    return result


@torch.inference_mode()
def adjust(net, frames, text, inside, config):
    import numpy as np
    from inference.models.reading_modes import layout, alternatives
    units = layout(text, inside)
    if config.get("quotes"):
        selected = [i for i, u in enumerate(units) if u[2][0]]
    else:
        selected = [i for i, _, _ in alternatives(units)]
    selected = [i for i in selected if units[i][1]-units[i][0] <= LIMIT]
    if not selected:
        return frames
    device = next(net.parameters()).device
    batch = inputs([describe(units, i) for i in selected], device)
    x = nn.utils.rnn.pad_sequence(batch, batch_first=True).cpu()
    valid = torch.arange(x.size(1))[None] < torch.tensor(list(map(len, batch)))[:, None]
    with torch.random.fork_rng(devices=[]):
        model = Inflection(**config["args"]).eval()
    outputs = []
    for weights in config["states"]:
        model.load_state_dict(weights)
        outputs.append(model(x, valid))
    target = torch.stack(outputs).mean(0).numpy()*180
    f = torch.as_tensor(frames, device=device)[None]
    pitch, voice = net(f, torch.ones(f.shape[:2], dtype=torch.bool, device=device), pitch_only=True)
    cents = 1200/(5*np.log(2))
    onset = (frames[:, -1] < -1+2/(7*np.exp(frames[:, -2]))) & (frames[:, 7] == 1)
    words = onset.cumsum()-1
    active = (voice[0].cpu().numpy() > 0) & (frames[:, 2] != config["silence"])
    shift = np.zeros(len(words), np.float32)
    for k, i in enumerate(selected):
        a, b = units[i][:2]
        if len(batch[k]) != b-a:
            raise ValueError("Inconsistent inflection clock")
        shift += offsets(words, active, pitch[0].cpu().numpy()*cents, a, target[k, :b-a])
    shift = np.convolve(np.pad(shift, 2), [.1, .2, .4, .2, .1], mode="valid")
    frames[:, -3] += shift/cents
    return frames
