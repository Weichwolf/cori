# SPDX-License-Identifier: GPL-3.0-only
"""Predict local reading style from sentence context and quotation structure."""

import numpy as np
import torch
from torch import nn

from inference.frontend.clauses import clauses
from inference.models.reading_dialogue import quoted, attribution, inverted_length
from inference.models.reading_prominence import sentence_vectors

CUES = 14
UNITS = (150., 150., .12, 3., .04)


def regions(text, inside=False):
    """Keep each continuous speaker turn within one sentence."""
    flags, _ = quoted(text, inside)
    words, marks, parts = [], {}, []
    prev = ""
    for tokens, mark in clauses(text, complete=True):
        parts.append((tokens, mark, prev))
        words.extend(tokens)
        marks[len(words)] = mark
        prev = mark
    if len(flags) != len(words):
        raise ValueError("Inconsistent style word clock")
    rows = []
    a = 0
    for b in range(1, len(words)+1):
        mark = marks.get(b)
        if b < len(words) and flags[b] == flags[a] and mark not in (".", "!", "?"):
            continue
        tag = not flags[a] and a > 0 and flags[a-1]
        tokens = words[a:b]
        cues = [flags[a], mark == "?", mark == "!", mark == ",", mark == ".",
                min(b-a, 20)/20, b-a <= 3, a == 0, b == len(words),
                tag and attribution(tokens), tag and bool(inverted_length(tokens)),
                marks.get(a) == ",", marks.get(a) in ("?", "!"), len(tokens) == 1]
        rows.append((a, b, cues))
        a = b
    return rows, parts


def features(rows, parts, semantic, device):
    x = torch.tensor([c for a, b, c in rows], dtype=torch.float32, device=device)
    if semantic:
        emb = sentence_vectors(parts, device)
        pooled = torch.stack([emb[a:b].mean(0) for a, b, _ in rows])
        x = torch.cat([x, .125*pooled], -1)
    return x


class Style(nn.Module):
    def __init__(self, width, semantic, latent):
        super().__init__()
        self.text = nn.Sequential(nn.Linear(CUES+768*semantic, width), nn.SiLU(), nn.Dropout(.2),
                                  nn.Linear(width, latent or len(UNITS)))
        if latent:
            self.encoder = nn.Sequential(nn.Linear(len(UNITS), width), nn.SiLU(), nn.Linear(width, latent))
            self.decoder = nn.Sequential(nn.Linear(latent, width), nn.SiLU(), nn.Linear(width, len(UNITS)))

    def forward(self, x):
        z = self.text(x)
        return self.decoder(z) if hasattr(self, "decoder") else z

    def reconstruct(self, y):
        return self.decoder(self.encoder(y))


@torch.inference_mode()
def predict(text, config, inside=False):
    if "modes" in config:
        from inference.models.reading_modes import predict as modes
        pairs = modes(text, inside, config["modes"])
        rows = [r for r, _ in pairs]
        values = np.array([[p, p, 0., tilt, 0.] for _, (p, _, tilt, _) in pairs])
        return rows, values.reshape(-1, 5)/UNITS
    if "delivery" in config:
        from inference.models.reading_delivery import predict as delivery
        rows, values = delivery(text, inside, config["delivery"])
        return rows, values[:, :5]
    if "narration" in config:
        from inference.models.reading_narration import predict as narrate
        return narrate(text, config["narration"], inside)
    rows, parts = regions(text, inside)
    x = features(rows, parts, config["semantic"], "cuda" if torch.cuda.is_available() else "cpu").cpu()
    model = Style(config["width"], config["semantic"], config["latent"]).eval()
    outputs = []
    for weights in config["states"]:
        model.load_state_dict(weights)
        outputs.append(model(x))
    values = torch.stack(outputs).mean(0).numpy()
    if config.get("reporting"):
        values[:, 2:] = 0
        words = [word for tokens, _, _ in parts for word in tokens]
        tags = []
        for index, (a, b, cues) in enumerate(rows):
            if cues[9] or cues[10]:
                length = 2 if cues[9] else inverted_length(words[a:b])
                tags.append((a, a+length, cues))
            else:
                values[index] = 0
                tags.append((a, b, cues))
        rows = tags
    return rows, values


def adjust(phones, counts, silence, rows, values):
    from inference.models.reading_prominence import apply
    changes = np.zeros((int(phones[:, 7].sum()), 3), dtype=np.float32)
    colour = np.zeros(len(changes), dtype=np.float32)
    for (a, b, _), value in zip(rows, values, strict=True):
        early, late, pace, tilt, _ = value.clip(-1., 1.)*UNITS
        phase = (np.arange(2*(b-a))+.5)/(2*(b-a))
        offsets = np.interp(phase, [.25, .75], [early, late])
        changes[a:b, 0] = pace/.2
        changes[a:b, 1:] = offsets.reshape(-1, 2)*np.log(2)/120
        colour[a:b] = tilt
    mode = "both" if changes[:, 0].any() else "pitch"
    counts, shift = apply(phones, counts, silence, changes, mode)
    ids = np.cumsum(phones[:, 7].astype(int))-1
    db = np.repeat(np.where((ids >= 0) & (phones[:, 2] != silence), colour[ids], 0.), counts)
    smooth = np.convolve(np.pad(db, 2), [.1, .2, .4, .2, .1], mode="valid")
    return counts, shift, smooth.astype(np.float32)
