# SPDX-License-Identifier: GPL-3.0-only
"""Predict bounded within-clause pitch changes on the existing reading clock."""

import numpy as np
import torch
from torch import nn

from inference.frontend.clauses import clauses
from inference.models.reading_prominence import (
    WIDTH, SentencePitch, condition, inputs, sentence_lengths, summarize, voiced_rank,
)
from inference.models.reading_shape import membership
from inference.models.vocoder import RATE, STEP


class WordAccent(SentencePitch):
    def __init__(self, width=64, depth=1, *, contour=False, information=False):
        super().__init__(width, depth, conditioned=True)
        self.contour = contour
        if information:
            from inference.models.reading_word_surprisal import INFORMATION_WIDTH
            self.project[0] = nn.Linear(self.project[0].in_features+INFORMATION_WIDTH, width)
        self.head[-1] = nn.Linear(width, 2 if contour else 1)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, valid):
        same = membership(x[..., WIDTH-5], valid)
        halves = x[..., -2:] > 0
        support = valid & halves.any(-1)
        outputs = self.head(self.encode(x, valid)).tanh()
        raw = outputs[..., 0]
        mean = (same.float() @ (raw*support)[..., None]).squeeze(-1)
        mean = mean/(same & support[:, None, :]).sum(-1).clamp_min(1)
        level = .18*(raw-mean)*support
        if not self.contour:
            return level
        slope = .14*outputs[..., 1]*valid*halves.all(-1)
        return torch.stack((level-slope, level+slope), -1)


def sentence_parts(text):
    parts = []
    previous = ""
    for words, mark in clauses(text, complete=True):
        parts.append((words, mark, previous))
        previous = mark
    return parts


def word_inputs(net, frames, text, silence):
    parts = sentence_parts(text)
    new = (frames[:, 7] == 1) & (frames[:, -1] < -1+2/(7*np.exp(frames[:, -2])))
    words = new.cumsum()-1
    lengths = sentence_lengths(parts)
    if sum(lengths) != words[-1]+1:
        raise ValueError("Accent word count differs from the phone clock")
    device = next(net.parameters()).device
    x = torch.as_tensor(frames, device=device)[None]
    valid = torch.ones(x.shape[:2], dtype=torch.bool, device=device)
    pitch, voice = net(x, valid, pitch_only=True)
    voiced = (voice[0] > 0).cpu().numpy()
    base = summarize(words, frames[:, 2] != silence, pitch[0].cpu().numpy(), voiced, 1000*STEP/RATE)
    base = torch.as_tensor(base, device=device, dtype=torch.float32)
    return condition(inputs(parts, base[:, 0], True, joined=True), base), base, words, lengths, voiced


def contour_shift(correction, words, speech, voiced):
    """Blend the two shifts around the midpoint of each word's voiced frames."""
    points = np.flatnonzero(speech & voiced & (words >= 0))
    weight = ((voiced_rank(words[points])-.38)/.24).clip(0, 1)
    offsets = np.searchsorted(words, np.arange(len(correction)+1))
    centers = np.searchsorted(points, offsets)
    shift = np.zeros(len(words), dtype=correction.dtype)
    for (left, right), (a, b), (early, late) in zip(
            zip(offsets, offsets[1:]), zip(centers, centers[1:]), correction, strict=True):
        blend = np.interp(np.arange(left, right), points[a:b], weight[a:b]) if b-a > 1 else .5
        shift[left:right] = early+(late-early)*blend
    return shift*speech


@torch.inference_mode()
def adjust(net, frames, text, silence, config, *, inside=False, quote_history=None):
    rows, base, words, lengths, voiced = word_inputs(net, frames, text, silence)
    information = config.get("information")
    timing = config.get("timing")
    timing_rows = None
    if information or timing:
        from inference.models.reading_word_surprisal import information_features, surprisal
        parts = sentence_parts(text)
        modes = (information, timing["information"] if timing else None)
        measured = surprisal([parts], rows.device)[0] if "surprisal" in modes else None

        def with_information(values):
            score = measured if values["information"] == "surprisal" else None
            extra = information_features(parts, values["frequency"], rows.device, score)
            return torch.cat((rows[..., :-4], extra, rows[..., -4:]), dim=-1)

        timing_rows = with_information(timing) if timing else None
        if information:
            rows = with_information(config)
    model = WordAccent(contour=config.get("contour", False), information=bool(information)).to(rows.device).eval()
    packed = nn.utils.rnn.pad_sequence(rows.split(lengths), batch_first=True)
    valid = torch.arange(packed.shape[1], device=rows.device) < rows.new_tensor(lengths)[:, None]
    predictions = []
    for state in config["states"]:
        model.load_state_dict(state)
        predictions.append(model(packed, valid)[valid])
    correction = torch.stack(predictions).mean(0)
    if "turn_register" in config:
        if information or model.contour or timing or "opening" in config:
            raise ValueError("Turn register requires scalar accents on the original word clock")
        from inference.models.reading_turn_register import adjust as register
        correction = register(rows, base, correction, lengths, text, inside, config["turn_register"],
                              history=quote_history)
    correction = correction.cpu().numpy()
    speech = frames[:, 2] != silence
    if model.contour:
        shift = contour_shift(correction, words, speech, voiced)
    else:
        shift = np.where(speech & (words >= 0), correction[words], 0.)
    frames[:, -3] += np.convolve(np.pad(shift, 2), [.1, .2, .4, .2, .1], mode="valid")
    if "opening" in config:
        if timing or information:
            raise ValueError("Opening corrections require the original word features and clock")
        from inference.models.reading_opening import adjust as opening_adjust
        return opening_adjust(frames, rows, lengths, sentence_parts(text), words, voiced, silence, config["opening"])
    if timing is not None:
        from inference.models.reading_word_timing import predict, redistribute
        frames = redistribute(frames, parts, predict(timing_rows, lengths, timing), silence)
    return frames
