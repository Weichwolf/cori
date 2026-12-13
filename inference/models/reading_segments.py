# SPDX-License-Identifier: GPL-3.0-only
"""Adjust speech phone durations using local context and word embeddings."""

import torch
from torch import nn

from inference.frontend.clauses import WIDTH, STRESS_WIDTH


class Segments(nn.Module):
    def __init__(self, size, width, semantic, stress):
        super().__init__()
        self.stress = stress
        self.embedding = nn.Embedding(size, 12)
        self.context = nn.Linear(768, 32) if semantic else None
        inputs = 5*12+5+WIDTH+STRESS_WIDTH*stress+1+32*semantic
        self.front = nn.Sequential(nn.Linear(inputs, width), nn.SiLU())
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Dropout(.15),
                                                  nn.Linear(width, width)) for _ in range(2))
        self.filters = nn.ModuleList(nn.Conv1d(width, width, 3, dilation=d, padding=d) for d in (1, 2))
        self.output = nn.Linear(width, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x, valid, vectors, words):
        phones = self.embedding(x[..., :5].long()).flatten(-2)
        fields = [phones, x[..., 5:10+WIDTH+STRESS_WIDTH*self.stress], (x[..., -1:].clamp_min(1.)/7).log()]
        if self.context is not None:
            fields.append(self.context(vectors*.25)[words])
        h = self.front(torch.cat(fields, -1))
        for block, conv in zip(self.blocks, self.filters):
            features = block(h)*valid[..., None]
            h = h+torch.nn.functional.silu(conv(features.transpose(1, 2)).transpose(1, 2))
        return self.output(h).squeeze(-1)*valid


@torch.inference_mode()
def adjust(text, features, counts, silence, models, strength=1.):
    """Retain all punctuation and breath lengths, including unprinted breaks."""
    import numpy as np
    from inference.frontend.clauses import clauses
    from inference.models.reading_semantics import vectors

    parts = list(clauses(text, complete=True))
    speech = features[:, 2] != silence
    phones = features[speech]
    starts = np.r_[np.flatnonzero(phones[:, 7]), len(phones)]
    sizes = [len(words) for words, _ in parts]
    if sum(sizes) != len(starts)-1:
        raise ValueError("Inconsistent text and phone counts")
    lengths = np.diff(starts[np.cumsum([0]+sizes)]).tolist()
    rows = torch.tensor(np.column_stack([phones, counts[speech]]), dtype=torch.float32)
    def pad(x):
        return nn.utils.rnn.pad_sequence(x.split(lengths), batch_first=True)

    x = pad(rows)
    index = pad(rows[:, 7].long().cumsum(0)-1)
    valid = torch.arange(x.shape[1]) < torch.tensor(lengths)[:, None]
    context = None
    if any(m["params"]["semantic"] for m in models):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        context = vectors(parts, device, all_words=True).cpu()
    from inference.backends.reading_graphs import Ensemble, run

    def build():
        nets = []
        for m in models:
            net = Segments(**m["params"])
            net.load_state_dict(m["weights"])
            nets.append(net.eval())
        return Ensemble(nets)

    delta = run("segments", build, x, valid, context, index)[valid]*strength
    result = counts.copy()
    result[speech] = (rows[:, -1]*delta.clamp(-.5, .5).exp()).round().clamp(2, 30).long().numpy()
    return result
