# SPDX-License-Identifier: GPL-3.0-only
"""Estimate a distribution of reading styles from a marked turn in context."""

import torch
from torch import nn

from inference.models.reading_narration import GROUPS, layout
from inference.models.reading_semantics import vectors

STRUCTURE = 15
HINTS = 23


def describe(units, i):
    a, b, cues, tokens, first, last = units[i]
    # Distinguish short inline quotations from complete reported speech.
    inline = bool(cues[0] and b-a == 1 and a and not any(cues[1:5])
                  and not first and not last and not any(cues[11:13]))
    sides = []
    for j, boundary in ((i-1, first), (i+1, last)):
        other = units[j][3] if 0 <= j < len(units) and not boundary else []
        sides.append(other[-10:] if j < i else other[:10])
    flags = [bool(g.intersection(s)) for s in sides for g in GROUPS]
    left, right = sides
    sequence = left+['"']+tokens+['"']+right
    return [*cues, inline, *flags], sequence, len(left)+1, len(tokens)


def encode(batch, device):
    x = torch.tensor([r[0] for r in batch], device=device, dtype=torch.float32)
    encoded = vectors([(r[1], "") for r in batch], device, all_words=True)
    blocks = encoded.split([len(r[1]) for r in batch])
    turn = torch.stack([h[a:a+n].mean(0) for h, (_, _, a, n) in zip(blocks, batch)])
    neighbours = torch.stack([torch.cat([h[:a], h[a+n:]]).mean(0)
                              for h, (_, _, a, n) in zip(blocks, batch)])
    return torch.cat([x, .1*turn, .1*neighbours], -1)


class Register(nn.Module):
    def __init__(self, inputs, width, groups):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Dropout(.3),
                                 nn.Linear(width, groups))

    def forward(self, x):
        return self.net(x)


def alternatives(units):
    """Pair explicit quote-final speech verbs with the same text using said."""
    for i, (a, b, cues, tokens, _, last) in enumerate(units[:-1]):
        following = units[i+1]
        words = following[3]
        if (not cues[0] or last or following[4] or following[2][0] or not words
                or tokens[-1] not in (",", "!", "?", ".")):
            continue
        j = int(words[0] in ("i", "you", "we", "he", "she", "it", "they"))
        if j >= len(words) or words[j] not in (GROUPS[2]-{"called"}) | {"whispered", "murmured"}:
            continue
        other = list(units)
        other[i+1] = (*following[:3], [*words[:j], "said", *words[j+1:]], *following[4:])
        yield i, describe(units, i), describe(other, i)


@torch.inference_mode()
def predict(text, inside, config):
    units = layout(text, inside)
    pairs = list(alternatives(units))
    if not pairs:
        return []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = encode([q for _, src, ref in pairs for q in (src, ref)], device).cpu()
    centres = config["centres"]
    with torch.random.fork_rng(devices=[]):
        model = Register(config["inputs"], 48, 4 if centres is None else len(centres)).eval()
    estimates = []
    for weights in config["states"]:
        model.load_state_dict(weights)
        z = model(x[:, :config["inputs"]])
        estimates.append(z if centres is None else z.softmax(1)@centres)
    mean = torch.stack(estimates).mean(0)
    change = (mean[::2]-mean[1::2])*torch.tensor([180., 2.5, 3., .024])
    return [(units[i][:3], delta) for (i, _, _), delta in zip(pairs, change.numpy())]
