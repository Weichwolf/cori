# SPDX-License-Identifier: GPL-3.0-only
"""Locate repeated openings within a sentence, including coordinated clauses."""

from inference.frontend.clauses import clauses
from inference.models.reading_paragraphs import offsets


def openings(text):
    """Yield the first word after each boundary and matching prefix lengths."""
    breaks = offsets(text)
    start = 0
    seen = []
    for words, mark in clauses(text, complete=True):
        if start in breaks:
            seen = []
        skip = int(len(words) > 1 and words[0] in ("and", "or", "but", "nor"))
        current = words[skip:]
        matches = []
        for previous in seen:
            n = 0
            for x, y in zip(previous, current):
                if x != y:
                    break
                n += 1
            matches.append(n)
        if matches and max(matches):
            yield start, skip, max(matches), matches[-1], sum(bool(n) for n in matches)
        seen.append(current)
        if mark in (".", "!", "?"):
            seen.clear()
        start += len(words)


def cues(text):
    from inference.models.reading_gaps import boundaries
    by_word = {i: (skip, length, last, count) for i, skip, length, last, count in openings(text)}
    for i, mark, lexical in boundaries(text):
        if i in by_word:
            skip, length, last, count = by_word[i]
            common = [skip, min(length, 4)/4, bool(last), min(count, 4)/4,
                      mark == ",", mark == ";", length >= 2]
            yield i, common+lexical


def model(size, width):
    from torch import nn
    head = nn.Linear(width, 4)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return nn.Sequential(nn.Linear(size, width), nn.SiLU(), head, nn.Tanh())


def adjust(text, phones, counts, silence, config):
    import numpy as np
    import torch
    from inference.models.vocoder import STEP, RATE
    from inference.models.reading_prominence import apply
    rows = list(cues(text))
    if not rows:
        return None
    starts = np.flatnonzero(phones[:, 7])
    x = torch.tensor([c for _, c in rows], dtype=torch.float32)[:, :config["size"]]
    net = model(config["size"], config["width"]).eval()
    predictions = []
    with torch.no_grad():
        for weights in config["states"]:
            net.load_state_dict(weights)
            predictions.append(net(x))
    changes = torch.stack(predictions).mean(0).numpy()
    pitch = np.zeros((len(starts), 3))
    for (i, _), (pause, end, early, late) in zip(rows, changes, strict=True):
        slot = starts[i]-1
        if config["pause"] and phones[slot, 2] == silence:
            counts[slot] = max(0, counts[slot]+round(pause*.15*RATE/STEP))
        if config["pitch"]:
            pitch[i-1, 2] += end
            pitch[i, 1:] += [early, late]
    return apply(phones, counts, silence, pitch, "pitch")[1] if config["pitch"] else None
