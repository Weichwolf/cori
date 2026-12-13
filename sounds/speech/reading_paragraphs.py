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
    if not mark and "layout" in config:
        ms = config["layout"][3 if text.startswith("\n\n\n") else 2]
        return max(minimum, round(ms*RATE/(1000*STEP))-tail)
    if mark not in (".", "?", "!"):
        return minimum
    right, end = next(clauses(text, complete=True))
    total = round(duration(left, mark, right, end, config)*RATE/(1000*STEP))
    return max(minimum, total-tail)


def previous_chunk(text, frames):
    import math
    return text, round(7*math.exp(float(frames[0, -1, -2])))


def unmarked(text, config):
    """Return the word index and learned duration of unpunctuated blank lines."""
    from control_clause import clauses
    parts = re.split(r"(\n(?:[ \t\r]*\n)+)", text)
    result = {}
    offset = 0
    for index in range(1, len(parts), 2):
        section = list(clauses(parts[index-1], complete=True))
        offset += sum(len(words) for words, _ in section)
        if section and not section[-1][1] and WORD.search(chunks(parts[index+1])):
            result[offset] = config[min(3, parts[index].count("\n"))]
    return result


def merge_layout(text, config, breaks):
    """Keep at least three words between a predicted breath and a forced gap."""
    forced = unmarked(text, config)
    for index in forced:
        for nearby in range(index-2, index+3):
            breaks.pop(nearby, None)
    breaks.update({index: ms/1000 for index, ms in forced.items()})
