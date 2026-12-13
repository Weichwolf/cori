# SPDX-License-Identifier: GPL-3.0-only
"""Estimate quote delivery from the available narration and reporting verbs."""

import torch
from torch import nn

from inference.models.reading_paragraphs import offsets
from inference.models.reading_semantics import vectors
from inference.models.reading_style import regions

MODES = ("local", "verb", "sentence", "past", "context")
GROUPS = ({"said", "added", "continued", "repeated", "remarked"},
          {"asked", "answered", "replied"},
          {"cried", "called", "shouted", "exclaimed", "yelled", "screamed"},
          {"whispered", "murmured", "softly", "quietly", "sighed"})


def layout(text, inside=False):
    rows, parts = regions(text, inside)
    breaks = offsets(text)
    words, ends = [], {}
    for tokens, mark, _ in parts:
        words.extend(tokens)
        ends[len(words)] = mark
    units = []
    for a, b, cues in rows:
        tokens = []
        for i in range(a, b):
            tokens.append(words[i])
            if ends.get(i+1):
                tokens.append(ends[i+1])
        units.append((a, b, cues, tokens, a in breaks, b in breaks))
    return units


def context(units, index):
    a, b, cues, tokens, first, last = units[index]
    left, right = [], []
    if index and not first and not units[index-1][2][0]:
        left = units[index-1][3][-12:]
    if index+1 < len(units) and not last and not units[index+1][2][0]:
        right = units[index+1][3][:12]
    return left, right


def inputs(text, inside=False, *, semantic=True):
    units = layout(text, inside)
    rows, hints = [], []
    for i, (a, b, cues, tokens, first, last) in enumerate(units):
        if not cues[0]:
            continue
        left, right = context(units, i)
        base = [*cues[1:7], cues[-1]]
        verb = [bool(group.intersection(side)) for side in (left, right) for group in GROUPS]
        hints.append([*base, *verb, bool(left), bool(right), first, last])
        rows.append((a, b, cues))
    if not rows:
        return [], None
    x = torch.tensor(hints, dtype=torch.float32)
    if semantic:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        segments = [(u[3], "") for u in units]
        features = vectors(segments, device, all_words=True)
        pieces = features.split([len(t) for t, _ in segments])
        pooled = []
        for i, unit in enumerate(units):
            if unit[2][0]:
                left, right = context(units, i)
                zero = features.new_zeros(768)
                pooled.append(torch.cat([pieces[i].mean(0),
                                         pieces[i-1][-len(left):].mean(0) if left else zero,
                                         pieces[i+1][:len(right)].mean(0) if right else zero]))
        x = torch.cat([x, .125*torch.stack(pooled).cpu()], -1)
    return rows, x


def select(x, mode):
    if mode == "local":
        return x[:, :7]
    if mode == "verb":
        return x[:, :19]
    if mode == "sentence":
        return torch.cat([x[:, :7], x[:, 19:19+768]], 1)
    if mode == "past":
        return torch.cat([x[:, :11], x[:, 15:16], x[:, 17:18], x[:, 19:19+1536]], 1)
    if mode != "context":
        raise ValueError("Unknown narration mode")
    return x


def network(size, width):
    return nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Dropout(.25), nn.Linear(width, 5))


@torch.inference_mode()
def predict(text, config, inside=False):
    mode = config["mode"]
    rows, x = inputs(text, inside, semantic=mode not in ("local", "verb"))
    if not rows:
        return [], torch.empty(0, 5).numpy()
    x = select(x, mode)
    model = network(x.size(1), config["width"]).eval()
    outputs = []
    for state in config["states"]:
        model.load_state_dict(state)
        outputs.append(model(x))
    return rows, torch.stack(outputs).mean(0).numpy()


def calls(text, inside=False):
    """Find explicit projected speech without treating names as calls."""
    units = layout(text, inside)
    for i, (a, b, cues, tokens, _, _) in enumerate(units):
        if not cues[0]:
            continue
        left, right = context(units, i)
        before = left[-6:] if left and left[-1] in (",", ":", ";") else []
        after = right[:3] if tokens[-1] in ("!", "?", ",") else []
        def verbs(side):
            return set(side).intersection(GROUPS[2]-{"called"}) or any(
                side[j:j+2] == ["called", "out"] for j in range(len(side)-1))
        l, r = bool(verbs(before)), bool(verbs(after))
        if l or r:
            words = before+after
            yield a, b, [l, r, cues[2], cues[1], cues[6], min(b-a, 12)/12,
                         "shouted" in words, "exclaimed" in words]


def call_model(width):
    return nn.Sequential(nn.Linear(8, width), nn.SiLU(), nn.Linear(width, 1))


@torch.inference_mode()
def gains(text, inside, config):
    rows = list(calls(text, inside))
    if not rows:
        return []
    if "median" in config:
        return [(a, b, config["median"]) for a, b, _ in rows]
    x = torch.tensor([c for a, b, c in rows], dtype=torch.float32)
    model = call_model(config["width"]).eval()
    outputs = []
    for weights in config["states"]:
        model.load_state_dict(weights)
        outputs.append(model(x).flatten())
    db = torch.stack(outputs).mean(0).clamp(0, 5).tolist()
    return [(a, b, level) for (a, b, _), level in zip(rows, db)]
