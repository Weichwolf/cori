# SPDX-License-Identifier: GPL-3.0-only
"""Preserve explicit paragraph breaks in the normalized word clock."""

import re

from inference.frontend.text import WORD, chunks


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
    from inference.backends.reading_graphs import ensemble
    with torch.no_grad():
        value = ensemble("paragraph", lambda: network(config["width"]), config["states"], x).item()
    return 1000*max(.7, min(2., value))


def quote_seams(text, inside=False):
    """Select marked paragraph seams with a quote on at least one side."""
    from inference.frontend.clauses import clauses
    from inference.models.reading_dialogue import quote_structure
    starts = offsets(text)
    if not starts:
        return
    parts = list(clauses(text, complete=True))
    flags, _, reopened = quote_structure(text, inside)
    index = 0
    for j, ((left, mark), (right, end)) in enumerate(zip(parts, parts[1:])):
        index += len(left)
        if index not in starts or mark not in (".", "!", "?"):
            continue
        a, b = flags[index-1:index+1]
        if a or b:
            raw = cues(left, mark, right, end, True)
            raw.extend([a, b, index in reopened, len(left) <= 3, len(right) <= 3])
            yield j, index, raw


def quote_network(width):
    from torch import nn
    return nn.Sequential(nn.Linear(15, width), nn.SiLU(), nn.Linear(width, 1))


def quote_duration(raw, config, baseline):
    import torch
    net = quote_network(config["width"]).eval()
    x = torch.tensor(raw, dtype=torch.float32)
    with torch.inference_mode():
        predictions = []
        for state in config["states"]:
            net.load_state_dict(state)
            predictions.append(net(x).item())
    seconds = sum(predictions)/len(predictions)
    if config.get("residual"):
        seconds += baseline/1000
    return 1000*max(.12, min(2., seconds))


def apply(text, config, internal, counts, inside=False):
    from inference.frontend.clauses import clauses
    from inference.models.vocoder import RATE, STEP
    starts = offsets(text)
    if not starts:
        return
    quotes = dict((pos, raw) for _, pos, raw in quote_seams(text, inside)) if "quote" in config else {}
    parts = list(clauses(text, complete=True))
    index = 0
    for i, (left, mark), (right, end) in zip(internal, parts[:-1], parts[1:], strict=True):
        index += len(left)
        if index in starts and mark in (".", "?", "!"):
            ms = duration(left, mark, right, end, config)
            if index in quotes:
                ms = quote_duration(quotes[index], config["quote"], ms)
            counts[i] = round(ms*RATE/(1000*STEP))


def lead(previous, text, config, minimum, previous_inside=False):
    """Extend the next leading silence by the gap still owed after streaming."""
    from inference.frontend.clauses import clauses
    from inference.models.vocoder import RATE, STEP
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
    ms = duration(left, mark, right, end, config)
    if "quote" in config:
        # Count the same words as clauses, including the normalization of titles.
        index = sum(len(words) for words, _ in clauses(before, complete=True))
        features = next((raw for _, pos, raw in quote_seams(before+text, previous_inside)
                         if pos == index), None)
        if features is not None:
            ms = quote_duration(features, config["quote"], ms)
    total = round(ms*RATE/(1000*STEP))
    return max(minimum, total-tail)


def previous_chunk(text, frames):
    import math
    return text, round(7*math.exp(float(frames[0, -1, -2])))


def unmarked(text, config):
    """Return the word index and learned duration of unpunctuated blank lines."""
    from inference.frontend.clauses import clauses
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
