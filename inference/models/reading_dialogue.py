# SPDX-License-Identifier: GPL-3.0-only
"""Track direct speech across clauses and correct its timing and intonation."""

import re

import torch
from torch import nn

from inference.frontend.text import WORD, chunks
from inference.frontend.clauses import WIDTH


def quoted(text, inside=False):
    """Return word flags and carry an open quotation into the next chunk."""
    flags, inside, _ = quote_structure(text, inside)
    return flags, inside


def quote_structure(text, inside=False):
    """Also locate a close followed by a new opening between two quoted words."""
    marked = chunks(text.replace("“", "\x01").replace("”", "\x02"))
    flags, reopened = [], set()
    closed = False
    for token in re.findall(WORD.pattern+r'|["\x01\x02]', marked):
        if token in ('"', "\x01", "\x02"):
            inside = not inside if token == '"' else token == "\x01"
            closed |= not inside
        else:
            if closed and inside and flags and flags[-1]:
                reopened.add(len(flags))
            flags.append(inside)
            closed = False
    return flags, inside, reopened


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
    if config.get("transition"):
        # The parent predicts within sentences. A quote may start in the next one.
        x = x[valid].unsqueeze(0)
        valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        model = Transition
    else:
        model = Dialogue
    net = model(config["width"], config["depth"]).eval()
    outputs = []
    for weights in config["states"]:
        net.load_state_dict(weights)
        outputs.append(net(x, valid)[valid])
    return scores+torch.stack(outputs).mean(0)


def inverted_length(words, *, partial=False):
    """Limit a verb-first reporting phrase to the verb and a short subject."""
    if len(words) < 2 or words[0] not in {"said", "cried", "replied", "continued", "shouted",
                                        "exclaimed", "asked"}:
        return 0
    if words[1] in {"the", "a", "an", "my", "his", "her", "our", "their", "your"}:
        return 3 if partial or len(words) >= 3 else 0
    if words[1] in {"to", "in", "with", "at", "that", "for", "of", "by", "on", "from"}:
        return 0
    return 2


def attribution(words):
    return (len(words) >= 2 and words[0] in {"i", "he", "she", "they", "we", "it"}
            and words[1] in {"said", "asked", "called", "answered", "replied", "cried",
                             "whispered", "shouted", "repeated", "exclaimed", "remarked",
                             "added", "continued"})


def tags(text, inside=False):
    """Flag a question or exclamation leaving a quotation before a reporting clause."""
    from inference.frontend.clauses import clauses
    parts = list(clauses(text, complete=True))
    flags, _ = quoted(text, inside)
    i = 0
    result = []
    for (words, mark), (following, _) in zip(parts, parts[1:]):
        i += len(words)
        result.append(mark in ("?", "!") and flags[i-1] and not flags[i] and attribution(following))
    return result


def switches(flags, valid):
    """Return signed change into speech (+1) or narration (-1) at each seam."""
    return (flags[:, 1:].float()-flags[:, :-1].float())*(valid[:, 1:] & valid[:, :-1])


def positions(flags, valid):
    """Distances one and two words before and after a change of quotation state."""
    from torch.nn.functional import pad
    edges = pad(switches(flags, valid), (2, 2))
    return edges.unfold(1, 4, 1)*valid[..., None]


class Transition(nn.Module):
    """Modify the two words on each side of a quote boundary within one passage."""

    def __init__(self, width, depth):
        super().__init__()
        self.depth = depth
        size = (0, WIDTH, WIDTH+768)[depth]
        self.front = nn.Sequential(nn.Linear(size+8, width), nn.SiLU(), nn.Dropout(.2))
        self.context = nn.Conv1d(width, width, 3, padding=1)
        self.head = nn.Linear(width, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, valid):
        where = positions(x[..., -1], valid)
        parent = x[..., -3:-1]
        cues = [where, x[..., WIDTH:WIDTH+1], x[..., -3:]]
        if self.depth:
            cues.append(x[..., :WIDTH])
        if self.depth == 2:
            cues.append(x[..., WIDTH+1:-3])
        h = self.front(torch.cat(cues, -1))*valid[..., None]
        context = self.context(h.transpose(1, 2)).transpose(1, 2)
        z = self.head(h+torch.nn.functional.silu(context)).tanh()
        pitch = (parent+z[..., 1:]).clamp(-1, 1)-parent
        return torch.cat((z[..., :1], pitch), -1)*where.ne(0).any(-1, keepdim=True)
