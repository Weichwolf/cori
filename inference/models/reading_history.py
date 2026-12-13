# SPDX-License-Identifier: GPL-3.0-only
"""Carry a compact text history between completed clauses and streamed chunks."""

import torch
from torch import nn

from inference.frontend.clauses import WIDTH
from inference.models.reading_prominence import condition


class History(nn.Module):
    def __init__(self, width, contextual):
        super().__init__()
        self.contextual = contextual
        self.pool = nn.Sequential(nn.Linear(WIDTH+769, width), nn.SiLU())
        self.memory = nn.GRU(width, width, batch_first=True)
        self.local = nn.Linear(WIDTH+773, width)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Dropout(.15), nn.Linear(width, 3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, pooled, clause, state=None):
        summary = self.pool(pooled)
        if self.contextual:
            context, state = self.memory(summary, state)
        else:
            # Identical parameters, resetting recurrent state before each clause.
            context = self.memory(summary.flatten(0, 1).unsqueeze(1))[0].reshape_as(summary)
            state = None
        h = self.local(x)+context.gather(1, clause[..., None].expand(-1, -1, context.size(2)))
        return self.head(h).tanh(), state


@torch.inference_mode()
def predict(rows, parts, base, config, history):
    lengths = [len(words) for words, _, _ in parts]
    pooled = torch.stack([x.mean(0) for x in rows.split(lengths)])
    ids = torch.arange(len(parts)).repeat_interleave(torch.tensor(lengths))
    x = condition(rows, base)
    scores = []
    net = History(config["width"], config["contextual"]).eval()
    for i, weights in enumerate(config["states"]):
        net.load_state_dict(weights)
        state = history.get(i) if history is not None else None
        output, state = net(x[None], pooled[None], ids[None], state)
        if history is not None:
            history[i] = state
        scores.append(output[0])
    return torch.stack(scores).mean(0)
