# SPDX-License-Identifier: GPL-3.0-only
"""Decode text-predicted pitch through a separately selected acoustic checkpoint."""


import torch
from torch import nn

from inference.models.reading_net import Melody


def predictor(state):
    return Melody(len(state["vocab"])+1, state["width"], state["attention"],
                  state.get("stress", False), state.get("phrase", False))


def attach(net, state):
    net.pitch_sources = nn.ModuleList()
    for source in state["pitch_sources"]:
        model = predictor(dict(state, **source))
        model.load_state_dict(source["weights"])
        net.pitch_sources.append(model)
    net.pitch_gain = state["pitch_gain"]
    if "band_gain" in state:
        net.register_buffer("band_gain", state["band_gain"])
    net.clause_mix = state.get("clause_mix", 0.)


def clause_pitch(sources, x, valid):
    """Apply the same frozen encoders on their training units, keeping all clocks."""
    from inference.frontend.clauses import WIDTH
    # A word onset spans a phone. Only its first frame starts the next clause.
    first_word = x[..., 10+WIDTH-5] > 0
    onset = (x[..., 7] > 0) & first_word & valid
    starts = torch.zeros_like(valid)
    starts[:, 0] = onset[:, 0]
    starts[:, 1:] = onset[:, 1:] & (x[:, 1:, -1] < x[:, :-1, -1])
    # Leave any leading silence with the first word.
    starts &= starts.long().cumsum(1) > 1
    starts[:, 0] = True
    rows, frames = starts.nonzero(as_tuple=True)
    offsets = rows*x.size(1)+frames
    ends = valid.sum(1)[rows]
    ends[:-1] = torch.where(rows[:-1] == rows[1:], frames[1:], ends[:-1])
    lengths = ends-frames
    clock = torch.arange(lengths.max(), device=x.device)
    mask = clock < lengths[:, None]
    ids = (offsets[:, None]+clock).masked_fill(~mask, 0)
    packed = x.flatten(0, 1)[ids].masked_fill(~mask[..., None], 0)
    contours = [source.analyze(packed, mask)[2][0] for source in sources]
    return x.new_zeros(valid.shape).masked_scatter(valid, torch.stack(contours).mean(0)[mask])


def bands(pitch, weights):
    """Split log pitch into four rates of movement about the reading mean."""
    from torch.nn.functional import avg_pool1d
    values = [pitch]
    pair = torch.stack((pitch*weights, weights), 1)
    for window in (9, 31, 99):
        local, mass = avg_pool1d(pair, window, 1, window//2).unbind(1)
        values.append(torch.where(mass > 1e-5, local/mass.clamp_min(1e-5), pitch))
    centre = (pitch*weights).sum(1, keepdim=True)/weights.sum(1, keepdim=True).clamp_min(1e-5)
    values.append(centre)
    return torch.stack([a-b for a, b in zip(values, values[1:])], -1)
