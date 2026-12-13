# SPDX-License-Identifier: GPL-3.0-only
"""Predict sentence pauses from text, paragraph layout and changes of voice."""

import torch
from torch import nn

from control_clause import clauses
from reading_dialogue import quoted, attribution, inverted_length
from reading_paragraphs import offsets
from reading_punctuation import sentence_pair

MARKS = (".", "!", "?")


def seams(text, inside=False):
    """Index by printed clause boundary, including skipped nonterminal marks."""
    parts = list(clauses(text, complete=True))
    flags, _ = quoted(text, inside)
    breaks = offsets(text)
    pos = 0
    for j, ((left, mark), (right, end)) in enumerate(zip(parts, parts[1:])):
        pos += len(left)
        if mark not in MARKS:
            continue
        pair = sentence_pair(parts, j)
        a, b = flags[pos-1], flags[pos]
        direct = attribution(right)
        inverted = bool(inverted_length(right))
        features = [mark == m for m in MARKS]+[pos in breaks, a, b, a != b,
                    direct, inverted, a and not b and not (direct or inverted),
                    min(len(left), 24)/12, min(len(right), 24)/12,
                    min(len(pair[0][0]), 40)/20, min(len(pair[1][0]), 40)/20,
                    len(left) <= 2, len(right) <= 2, end in ("?", "!"),
                    right[0] in ("he", "she", "they", "i", "we"),
                    right[0] in ("and", "but", "then", "so"),
                    left[0] in ("why", "what", "when", "where", "how", "who")]
        yield j, features, pair


def eligible(row):
    """Only untagged questions and exclamations within a paragraph."""
    _, cues, pair = row
    return pair[0][1] in ("?", "!") and not (cues[3] or cues[7] or cues[8])


def inputs(rows, mode, device):
    raw = [r[1] for r in rows]
    if mode == "semantic":
        from reading_punctuation import features
        return features(raw, [r[2] for r in rows], device)
    x = torch.tensor(raw, device=device, dtype=torch.float32)
    return x[:, :4] if mode == "layout" else x


def network(size, width):
    return nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Dropout(.2),
                         nn.Linear(width, 1))


@torch.inference_mode()
def predict(rows, config):
    if not rows:
        return []
    mode = config["mode"]
    device = "cuda" if mode == "semantic" and torch.cuda.is_available() else "cpu"
    x = inputs(rows, mode, device).cpu()
    net = network(x.size(1), config["width"]).eval()
    results = []
    for state in config["states"]:
        net.load_state_dict(state)
        results.append(net(x).flatten())
    return torch.stack(results).mean(0).clamp(.12, 2.2).tolist()


def adjust(text, inside, internal, counts, config, previous=None):
    """For a released chunk, credit the audio already emitted at its end."""
    from vocoder import RATE, STEP
    rows = list(seams(text, inside))
    leading = None
    if previous:
        before, tail, was_inside = previous
        parts = list(clauses(before, complete=True))
        if parts and parts[-1][1] in MARKS:
            index = len(parts)-1
            leading = next((r for r in seams(before+" "+text, was_inside) if r[0] == index), None)
        if leading:
            rows.append(leading)
    if config.get("selective"):
        rows = [r for r in rows if eligible(r)]
        if leading and not eligible(leading):
            leading = None
    values = predict(rows, config)
    weight = config.get("weight", 1.)

    def mix(baseline, seconds):
        return round((1-weight)*baseline+weight*seconds*RATE/STEP)

    if leading:
        counts[0] = max(counts[0], mix(counts[0]+tail, values[-1])-tail)
        rows, values = rows[:-1], values[:-1]
    for (index, _, _), seconds in zip(rows, values, strict=True):
        phone = internal[index]
        counts[phone] = mix(counts[phone], seconds)
