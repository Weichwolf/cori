# SPDX-License-Identifier: GPL-3.0-only
"""Sentence pitch residuals for questions and exclamations."""

import numpy as np
import torch
from torch import nn

from inference.frontend.clauses import clauses
from inference.frontend.lexical_features import lexical
from inference.models.reading_dialogue import quoted
from inference.models.reading_questions import features as question_type

KNOTS = 5
GLOBAL = 11


def spans(text, inside=False):
    """Keep the complete sentence in context but exclude reporting clauses."""
    flags, _ = quoted(text, inside)
    start = offset = 0
    sentence = []
    for words, mark in clauses(text, complete=True):
        sentence.extend(words)
        offset += len(words)
        if mark in ("?", "!"):
            if flags[offset-1]:
                ids = np.flatnonzero(flags[start:offset])+start
            else:
                ids = np.arange(start, offset)
            yield ids, [sentence[i-start] for i in ids], mark, flags[offset-1]
        if mark in (".", "!", "?"):
            start = offset
            sentence = []


def inputs(words, mark, dialogue):
    n = len(words)
    shared = [*question_type(words), mark == "?", mark == "!", dialogue, min(n, 24)/24, n <= 3]
    rows = []
    for i, word in enumerate(words):
        phase = (i+np.array([.25, .75]))/n
        weights = np.maximum(0, 1-abs(phase[:, None]*(KNOTS-1)-np.arange(KNOTS)))
        rows.append([*shared, i == 0, i == n-1, (i+.5)/n, *lexical(word), *weights.flatten()])
    return torch.tensor(rows, dtype=torch.float32)


class Expression(nn.Module):
    def __init__(self, width, local):
        super().__init__()
        self.local = local
        size = GLOBAL+3+len(lexical("")) if local else GLOBAL
        self.net = nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Linear(width, 2 if local else KNOTS))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        if self.local:
            return 1.73*self.net(x[..., :-2*KNOTS]).tanh()
        curve = 1.73*self.net(x[..., :1, :GLOBAL]).tanh()
        weights = x[..., -2*KNOTS:].unflatten(-1, (2, KNOTS))
        return (weights*curve.unsqueeze(-2)).sum(-1)


@torch.inference_mode()
def shift(text, phones, counts, silence, config, inside=False):
    from inference.models.reading_prominence import apply
    changes = np.zeros((int(phones[:, 7].sum()), 3), dtype=np.float32)
    model = Expression(config["width"], config["local"]).eval()
    for ids, words, mark, dialogue in spans(text, inside):
        x = inputs(words, mark, dialogue)
        predictions = []
        for weights in config["states"]:
            model.load_state_dict(weights)
            predictions.append(model(x))
        # The existing pitch interpolator expects 0.1 natural-log units per step.
        changes[ids, 1:] = torch.stack(predictions).mean(0).numpy()*np.log(2)/1.2
    changes[:, 1:] = changes[:, 1:].clip(-1, 1)
    return apply(phones, counts, silence, changes, "pitch")[1]
