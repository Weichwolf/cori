# SPDX-License-Identifier: GPL-3.0-only
"""Track direct speech across clauses and correct its timing and intonation."""

import re

import torch
from torch import nn

from bank import WORD, chunks
from control_clause import WIDTH


def quoted(text, inside=False):
    """Return word flags and carry an open quotation into the next chunk."""
    marked = chunks(text.replace("“", "\x01").replace("”", "\x02"))
    flags = []
    for token in re.findall(WORD.pattern+r'|["\x01\x02]', marked):
        if token == '"':
            inside = not inside
        elif token in ("\x01", "\x02"):
            inside = token == "\x01"
        else:
            flags.append(inside)
    return flags, inside


class Dialogue(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(WIDTH+1+768+3, width), nn.SiLU(), nn.Dropout(.25))
        self.blocks = nn.ModuleList(nn.Conv1d(width, width, 3, dilation=d, padding=d)
                                    for d in (1, 2, 4)[:depth])
        self.out = nn.Linear(width, 3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, valid):
        mask = valid.unsqueeze(-1)
        h = self.project(x)*mask
        for block in self.blocks:
            h = (h+torch.nn.functional.silu(block(h.transpose(1, 2)).transpose(1, 2)))*mask
        # Corrections are bounded and leave unquoted speech untouched.
        parent = x[..., -3:-1]
        delta = self.out(h).tanh()
        pitch = (parent+delta[..., 1:]).clamp(-1, 1)-parent
        return torch.cat((delta[..., :1], pitch), -1)*x[..., -1:]*mask


def adjust(text, padded, valid, scores, config, inside=False):
    flags, _ = quoted(text, inside)
    if len(flags) != len(scores):
        raise ValueError("Word count and dialogue flags differ")
    if not any(flags):
        return scores
    extra = padded.new_zeros((*valid.shape, 3))
    extra[valid] = torch.cat([scores[:, 1:], padded.new_tensor(flags)[:, None]], 1)
    x = torch.cat([padded, extra], -1)
    net = Dialogue(config["width"], config["depth"]).eval()
    outputs = []
    for weights in config["states"]:
        net.load_state_dict(weights)
        outputs.append(net(x, valid)[valid])
    return scores+torch.stack(outputs).mean(0)


def attribution(words):
    return (len(words) >= 2 and words[0] in {"i", "he", "she", "they", "we", "it"}
            and words[1] in {"said", "asked", "called", "answered", "replied", "cried",
                             "whispered", "shouted", "repeated", "exclaimed", "remarked",
                             "added", "continued"})


def tags(text, inside=False):
    """Flag a question or exclamation leaving a quotation before a reporting clause."""
    from control_clause import clauses
    parts = list(clauses(text, complete=True))
    flags, _ = quoted(text, inside)
    i = 0
    result = []
    for (words, mark), (following, _) in zip(parts, parts[1:]):
        i += len(words)
        result.append(mark in ("?", "!") and flags[i-1] and not flags[i] and attribution(following))
    return result
