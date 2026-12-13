# SPDX-License-Identifier: GPL-3.0-only
"""Predict and smooth the level change when a reader returns to narration."""

import numpy as np
import torch
from torch import nn

from inference.frontend.clauses import clauses
from inference.models.reading_dialogue import attribution, inverted_length, quoted
from inference.models.vocoder import STEP, RATE


def spans(text, inside=False, *, inverted=False):
    flags, _ = quoted(text, inside)
    if not any(flags):
        return
    words, marks = [], {}
    for tokens, mark in clauses(text, complete=True):
        words.extend(tokens)
        marks[len(words)] = mark
    if len(flags) != len(words):
        raise ValueError("Inconsistent quotation clock")
    for k in range(1, len(words)):
        if not flags[k-1] or flags[k]:
            continue
        end = k+1
        while end < min(k+6, len(words)) and not flags[end] and end not in marks:
            end += 1
        start = k-2 if k >= 2 and flags[k-2] else k-1
        tag = attribution(words[k:end])
        mark = marks.get(k)
        if inverted:
            length = inverted_length(words[k:end]) if mark in (",", "!", "?") else 0
            if length:
                yield start, k, k+length, [True, mark == ",", mark == "?", mark == "!",
                                           length == 2, words[k+1] in ("i", "he", "she", "we", "they"),
                                           words[k] == "said", length/6]
            continue
        yield start, k, end, [tag, mark == ",", mark in ("?", "!"), mark == ".",
                              end-k == 2, words[k] in ("i", "he", "she", "we", "they"),
                              k+1 < end and words[k+1] == "said", (end-k)/6]


class Relative(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, width), nn.SiLU(), nn.Linear(width, 6))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return 7*self.net(x).tanh()


def reporting_levels(segments, config, *, graph="reporting"):
    from inference.backends.reading_graphs import ensemble
    x = torch.tensor([s[-1] for s in segments], dtype=torch.float32)
    with torch.no_grad():
        return ensemble(graph, lambda: Relative(config["width"]), config["states"], x).numpy().clip(-7, 0)


def envelope(text, frames, config, inside=False):
    segments = []
    if "tags" in config:
        segments = [s for s in spans(text, inside) if s[-1][0] or not config["tags"]]
    inverted = list(spans(text, inside, inverted=True)) if "inverted" in config else []
    extra = ("cadence", "calls", "reset_level", "delivery", "modes")
    if not segments and not inverted and not any(k in config for k in extra):
        return None
    values = list(reporting_levels(segments, config)) if segments else []
    if inverted:
        segments.extend(inverted)
        values.extend(reporting_levels(inverted, config["inverted"], graph="inverted_reporting"))
    f = frames[0].cpu().numpy()
    onset = (f[:, -1] < -1+2/(7*np.exp(f[:, -2]))) & (f[:, 7] == 1)
    starts = np.r_[np.flatnonzero(onset), len(f)]*STEP
    if len(starts)-1 != len(quoted(text, inside)[0]):
        raise ValueError("Inconsistent frame count")
    db = np.zeros(len(f)*STEP, dtype=np.float32)
    for (_, k, end, _), gains in zip(segments, values, strict=True):
        for i in range(k, end):
            db[starts[i]:starts[i+1]] = gains[i-k]
    if "cadence" in config:
        from inference.models.reading_cadence import gain
        db += gain(text, f, config["cadence"])
    if "calls" in config:
        from inference.models.reading_narration import gains as call_gains
        words = onset.cumsum()-1
        active = f[:, 2] != config["calls"]["silence"]
        for a, b, level in call_gains(text, inside, config["calls"]):
            db.reshape(-1, STEP)[active & (words >= a) & (words < b)] += level
    if "modes" in config:
        from inference.models.reading_modes import predict
        words = onset.cumsum()-1
        active = f[:, 2] != config["modes"]["silence"]
        for (a, b, _), delta in predict(text, inside, config["modes"]):
            db.reshape(-1, STEP)[active & (words >= a) & (words < b)] += delta[1].clip(-3., 3.)
    if "delivery" in config:
        from inference.models.reading_delivery import gains, predict
        rows, values = predict(text, inside, config["delivery"])
        active = f[:, 2] != config["delivery"]["silence"]
        db.reshape(-1, STEP)[:] += gains(rows, values, onset.cumsum()-1, active)[:, None]
    if config.get("reset_level"):
        db += np.repeat(f[:, -4], STEP)
    return smooth_gain(db, frames.device)


def smooth_gain(db, device):
    # Smooth step changes over 50 ms, independent of decoder block boundaries.
    radius = round(.025*RATE)
    total = np.cumsum(np.pad(db, (radius+1, radius)), dtype=float)
    smooth = (total[2*radius+1:]-total[:-2*radius-1])/(2*radius+1)
    return torch.from_numpy(np.power(10, smooth/20).astype(np.float32)).to(device)
