# SPDX-License-Identifier: GPL-3.0-only
"""Joint timing and pitch corrections at a word's primary vowel."""

import numpy as np
import torch
from torch import nn

from inference.frontend.clauses import WIDTH, clauses
from inference.frontend.lexical_features import GROUPS, lexical
from inference.models.reading_prominence import SentencePitch, inputs, sentence_lengths
from inference.models.vocoder import RATE, STEP

CONTENT = 10+len(lexical(""))+len(GROUPS)
FRAME = 1000*STEP/RATE


def anchors(phones):
    stress = phones[:, 10+WIDTH:]
    single = (stress[:, 6] == .25) & (phones[:, CONTENT] == 1)
    return (stress[:, 3] == 1) & (single | (stress[:, 8] == 1))


def describe(phones, counts, silence):
    """Return one row per word, retaining unaccented context words."""
    ids = np.cumsum(phones[:, 7].astype(int))-1
    speech = (ids >= 0) & (phones[:, 2] != silence)
    n = int(ids[-1])+1
    duration = np.bincount(ids[speech], weights=counts[speech], minlength=n)
    index = np.flatnonzero(anchors(phones) & speech)
    words = ids[index]
    if len(np.unique(words)) != len(words):
        raise ValueError("Multiple primary vowels in one word")
    features = np.zeros((n, 5), dtype=np.float32)
    features[:, 0] = duration*FRAME
    features[words, 1] = phones[index, 2]
    features[words, 2] = np.log(counts[index]/7)
    features[words, 3] = counts[index]/duration[words]
    features[words, 4] = phones[index, 12+WIDTH]
    return features, index, words


class Nucleus(SentencePitch):
    def __init__(self, width, depth, size):
        super().__init__(width, depth)
        self.phone = nn.Embedding(size, 16, padding_idx=0)
        self.project[0] = nn.Linear(WIDTH+769+19, width)
        self.head[-1] = nn.Linear(width, 3)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, valid):
        emb = self.phone(x[..., -4].long())
        features = torch.cat((x[..., :-4], emb, x[..., -3:]), -1)
        return self.corrections(features, valid)


def retime(counts, index, scores):
    result = counts.copy()
    result[index] = np.rint(counts[index]*np.exp(.3*scores[:, 0])).clip(2, 36).astype(int)
    return result


def contour(counts, index, scores):
    """Use quarter and three-quarter targets with a short transition at either edge."""
    edges = np.r_[0, counts.cumsum()]
    shift = np.zeros(edges[-1], dtype=np.float32)
    for i, (_, left, right) in zip(index, scores, strict=True):
        phase = (np.arange(counts[i])+.5)/counts[i]
        shift[edges[i]:edges[i+1]] = np.interp(phase, [.25, .75], [left, right])*.5
    return np.convolve(np.pad(shift, 1), [.2, .6, .2], mode="valid").astype(np.float32)


@torch.inference_mode()
def predict(text, phones, counts, silence, config):
    parts = []
    previous = ""
    for words, mark in clauses(text, complete=True):
        parts.append((words, mark, previous))
        previous = mark
    details, index, ids = describe(phones, counts, silence)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    times = torch.tensor(details[:, 0], device=device)
    features = inputs(parts, times, True, joined=True).cpu()
    x = torch.cat((features, torch.from_numpy(details[:, 1:])), -1)
    lengths = sentence_lengths(parts)
    padded = nn.utils.rnn.pad_sequence(x.split(lengths), batch_first=True)
    valid = torch.arange(padded.size(1)) < torch.tensor(lengths)[:, None]
    net = Nucleus(config["width"], config["depth"], config["size"]).eval()
    scores = []
    for weights in config["states"]:
        net.load_state_dict(weights)
        scores.append(net(padded, valid)[valid])
    out = torch.stack(scores).mean(0).numpy()[ids]
    out[:, 0] *= config.get("duration_gain", 1.)
    out[:, 1:] *= config.get("pitch_gain", 1.)
    updated = retime(counts, index, out)
    return updated, contour(updated, index, out)
