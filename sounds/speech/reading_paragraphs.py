# SPDX-License-Identifier: GPL-3.0-only
"""Preserve explicit paragraph breaks in the normalized word clock."""

import re

from bank import WORD, chunks


def offsets(text):
    parts = re.split(r"\n[ \t\r]*\n", chunks(text))
    start = 0
    result = set()
    for part in parts[:-1]:
        start += len(WORD.findall(part))
        result.add(start)
    return result


def cues(left, mark, right, end, paragraph):
    return [paragraph, mark == ".", mark == "!", mark == "?", min(len(left), 16)/8,
            min(len(right), 16)/8, end == ",", end in ("?", "!"),
            right[0] in ("he", "she", "i", "we", "they"), right[0] in ("but", "and", "then")]


def network(width):
    from torch import nn
    return nn.Sequential(nn.Linear(10, width), nn.SiLU(), nn.Linear(width, 1))


def duration(left, mark, right, end, config):
    if "median" in config:
        return config["median"]
    import torch
    x = torch.tensor(cues(left, mark, right, end, True), dtype=torch.float32)
    net = network(config["width"]).eval()
    with torch.no_grad():
        values = []
        for state in config["states"]:
            net.load_state_dict(state)
            values.append(float(net(x).item()))
    return 1000*max(.7, min(2., sum(values)/len(values)))


def apply(text, config, internal, counts):
    from control_clause import clauses
    from vocoder import RATE, STEP
    starts = offsets(text)
    if not starts:
        return
    parts = list(clauses(text, complete=True))
    index = 0
    for i, (left, mark), (right, end) in zip(internal, parts[:-1], parts[1:], strict=True):
        index += len(left)
        if index in starts and mark in (".", "?", "!"):
            counts[i] = round(duration(left, mark, right, end, config)*RATE/(1000*STEP))


def lead(previous, text, config, minimum):
    """Extend the next leading silence by the gap still owed after streaming."""
    from control_clause import clauses
    from vocoder import RATE, STEP
    if not previous or not text.startswith("\n\n"):
        return minimum
    before, tail = previous
    left, mark = list(clauses(before, complete=True))[-1]
    if mark not in (".", "?", "!"):
        return minimum
    right, end = next(clauses(text, complete=True))
    total = round(duration(left, mark, right, end, config)*RATE/(1000*STEP))
    return max(minimum, total-tail)


def previous_chunk(text, frames):
    import math
    return text, round(7*math.exp(float(frames[0, -1, -2])))
