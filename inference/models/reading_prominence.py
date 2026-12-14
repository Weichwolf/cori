# SPDX-License-Identifier: GPL-3.0-only
"""Predict duration and pitch residuals from contextual word representations."""

import numpy as np
import torch
from torch import nn

from inference.frontend.clauses import WIDTH, clauses, word_features
from inference.models.reading_semantics import vectors


def sentence_vectors(parts, device):
    """Run BERT across clause breaks, keeping only first pieces of actual words."""
    sentences, tokens, keep = [], [], []
    for words, mark, previous in parts:
        if tokens and (not previous or previous in (".", "!", "?")):
            sentences.append((tokens, ""))
            tokens = []
        tokens.extend(words)
        keep.extend([True]*len(words))
        if mark:
            tokens.append(mark)
            keep.append(False)
    if tokens:
        sentences.append((tokens, ""))
    embedded = vectors(sentences, device, all_words=True)
    return embedded[torch.tensor(keep, device=device)]


def inputs(parts, duration, semantic, *, joined=False):
    base = np.concatenate([word_features(*part) for part in parts])
    lexical = torch.from_numpy(base).to(duration.device)
    clock = (duration[:, None].clamp_min(10)/200).log()
    x = torch.cat([lexical, clock], 1)
    if semantic:
        if joined:
            embeddings = sentence_vectors(parts, str(duration.device))
        else:
            tokens = [(words, mark) for words, mark, _ in parts]
            embeddings = vectors(tokens, str(duration.device), all_words=True)
        x = torch.cat([x, .25*embeddings], 1)
    return x


class Prominence(nn.Module):
    def __init__(self, semantic, neighbors, width=64):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(WIDTH+1+768*semantic, width), nn.SiLU(), nn.Dropout(.25))
        self.links = nn.Conv1d(width, width, 3, padding=1) if neighbors else None
        self.head = nn.Linear(width, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, valid):
        h = self.project(x)*valid.unsqueeze(-1)
        if self.links is not None:
            h = h+torch.nn.functional.silu(self.links(h.transpose(1, 2)).transpose(1, 2))
        return self.head(h)*valid.unsqueeze(-1)


def retime(counts, adjustment, vowels=None):
    """Round a word once and distribute frame changes across its phones."""
    target = round(counts.sum()*np.exp(np.clip(adjustment, -.30, .30)))
    return allocate(counts, target, vowels)


def allocate(counts, target, vowels=None):
    """Allocate an integer speech budget among a word's phones."""
    if target < 2*len(counts):
        return np.full_like(counts, 2)
    weights = counts if vowels is None else counts*np.where(vowels, 3., 1.)
    ideal = counts+(target-counts.sum())*weights/weights.sum()
    result = np.maximum(2, np.floor(ideal).astype(int))
    while result.sum() < target:
        result[np.argmax(ideal-result)] += 1
    while result.sum() > target and (result > 2).any():
        result[np.argmax(np.where(result > 2, result-ideal, -np.inf))] -= 1
    return result


def apply(phones, counts, silence, adjustments, mode, vowels=None):
    """Return the new phone clock and one smooth correction per frame."""
    counts = counts.copy()
    starts = np.flatnonzero(phones[:, 7])
    if len(starts) != len(adjustments):
        raise ValueError("Inconsistent word predictions")
    spans = []
    for i, (start, end) in enumerate(zip(starts, [*starts[1:], len(phones)])):
        while end > start and phones[end-1, 2] == silence:
            end -= 1
        if mode != "pitch":
            local = vowels[start:end] if vowels is not None else None
            counts[start:end] = retime(counts[start:end], adjustments[i, 0]*.2, local)
        spans.append((start, end))
    edges = np.cumsum(np.r_[0, counts])
    shift = np.zeros(edges[-1], dtype=np.float32)
    if mode != "duration":
        for (_, left, right), (a, b) in zip(adjustments, spans, strict=True):
            length = edges[b]-edges[a]
            shift[edges[a]:edges[b]] = np.interp((np.arange(length)+.5)/length, [.25, .75],
                                                  np.clip([left, right], -1., 1.)*.5)
        shift = np.convolve(np.pad(shift, 2), [.1, .2, .4, .2, .1], mode="valid")
    return counts, shift


@torch.inference_mode()
def predict(text, phones, counts, silence, config, *, inside=False, base=None, history=None):
    from inference.models.vocoder import RATE, STEP
    parts = []
    previous = history.get("mark", "") if history is not None and config.get("history") else ""
    for words, mark in clauses(text, complete=True):
        parts.append((words, mark, previous))
        previous = mark
    ids = np.cumsum(phones[:, 7].astype(int))-1
    keep = (phones[:, 2] != silence) & (ids >= 0)
    milliseconds = np.bincount(ids[keep], weights=counts[keep])*1000*STEP/RATE
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = torch.as_tensor(milliseconds, dtype=torch.float32, device=device)
    rows = inputs(parts, d, config["semantic"], joined=config.get("joined", False)).cpu()
    if config.get("history"):
        from inference.models.reading_history import predict as predict_history
        scores = predict_history(rows, parts, base, config, history)
        if history is not None:
            history["mark"] = previous
        return apply(phones, counts, silence, scores.numpy(), config["mode"])
    if config.get("conditioned"):
        rows = condition(rows, base)
    sentence = "depth" in config
    lengths = [len(words) for words, _, _ in parts]
    if sentence and "codes" not in config:
        lengths = sentence_lengths(parts)
    padded = nn.utils.rnn.pad_sequence(rows.split(lengths), batch_first=True)
    valid = torch.arange(padded.shape[1]) < torch.tensor(lengths)[:, None]
    from inference.backends.reading_graphs import ensemble

    def factory():
        if sentence:
            return sentence_model(config)
        return Prominence(config["semantic"], config["neighbors"], config.get("width", 64))

    result = ensemble("prominence", factory, config["states"], padded, valid)[valid]
    mode = config["mode"]
    if "dialogue" in config:
        from inference.models.reading_dialogue import adjust
        result = adjust(text, padded, valid, result, config["dialogue"], inside)
        mode = "both"
    adjustment = result.numpy()
    adjustment[:, 0] *= config.get("scale", 1.)
    if config.get("preserve"):
        cursor = 0
        for length in lengths:
            group = slice(cursor, cursor+length)
            adjustment[group, 0] = preserve(milliseconds[group], adjustment[group, 0])
            cursor += length
    vowels = np.isin(phones[:, 2], config["vowels"]) if "vowels" in config else None
    return apply(phones, counts, silence, adjustment, mode, vowels)

def preserve(duration, changes):
    """Redistribute time within each clause at the original predicted pace."""
    ratio = np.exp(.2*changes)
    return changes-5*np.log(np.average(ratio, weights=duration))


def sentence_lengths(parts):
    """Join adjacent clauses within each passage up to a sentence boundary."""
    lengths = []
    for words, _, previous in parts:
        if not previous or previous in (".", "!", "?"):
            lengths.append(0)
        lengths[-1] += len(words)
    return lengths


class SentencePitch(nn.Module):
    """Predict pitch shifts for each half-word with masked sentence attention."""

    def __init__(self, width, depth, *, conditioned=False, hierarchy=False):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(WIDTH+1+768, width), nn.SiLU(), nn.Dropout(.25))
        self.local = nn.Conv1d(width, width, 3, padding=1)
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(
            width, 4, 2*width, dropout=.15, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(depth))
        self.hierarchy = hierarchy
        self.base = nn.Linear(4, width, bias=False) if conditioned else None
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 if hierarchy else 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def encode(self, x, valid):
        if self.base is None:
            h = self.project(x)
        else:
            h = self.project(x[..., :-4])+self.base(x[..., -4:])
        h = h*valid.unsqueeze(-1)
        h = h+torch.nn.functional.silu(self.local(h.transpose(1, 2)).transpose(1, 2))
        for block in self.blocks:
            h = block(h, src_key_padding_mask=~valid)
        return h

    def corrections(self, x, valid):
        raw = self.head(self.encode(x, valid))
        if self.hierarchy:
            raw = contour(raw, x[..., WIDTH-5], valid)
        return raw.tanh()*valid.unsqueeze(-1)

    def forward(self, x, valid):
        return torch.nn.functional.pad(self.corrections(x, valid), (1, 0))


def sentence_model(config):
    if "shape" in config:
        from inference.models.reading_shape import Shape
        return Shape(config["width"], config["depth"], config["shape"], choice=config["choice"])
    if "codes" in config:
        from inference.models.reading_codes import Codes
        return Codes(config["width"], config["depth"], config["codes"], config["residual"], config["choice"])
    if config.get("rhythm"):
        from inference.models.reading_rhythm import Rhythm
        return Rhythm(config["width"], config["depth"], config["components"],
                      separate=config["separate"], playback=True)
    if "components" in config:
        from inference.models.reading_mixture import Trajectories
        return Trajectories(config["width"], config["depth"], config["components"], config["choice"])
    return SentencePitch(config["width"], config["depth"],
                         conditioned=config.get("conditioned", False),
                         hierarchy=config.get("hierarchy", False))


def contour(raw, starts, valid):
    """Combine a shared clause register, centred word accents and local slopes."""
    register, accent, slope = raw.unbind(-1)
    group = (starts.bool() & valid).long().cumsum(1)
    same = (group[:, :, None] == group[:, None, :]) & valid[:, None, :]
    offset = (same*(register-accent)[:, None, :]).sum(2)/same.sum(2).clamp_min(1)
    level = accent+offset
    return torch.stack((level-slope, level+slope), -1)


def condition(x, base):
    """Only the predicted halves and their support enter the sentence network."""
    if base is None or base.shape != (len(x), 5):
        raise ValueError("Expected five predicted features per word")
    return torch.cat((x, base[:, 1:3], (base[:, 3:5] >= 2).to(x.dtype)), 1)


def voiced_rank(ids):
    """Return the fractional position of each voiced sample within its word."""
    left = np.searchsorted(ids, ids)
    right = np.searchsorted(ids, ids, side="right")
    return (np.arange(len(ids))-left)/(right-left)


def summarize(words, speech, pitch, voiced, interval):
    """Word durations in ms and mean log pitch on each voiced half."""
    keep = speech & (words >= 0)
    n = int(words[-1])+1
    duration = np.bincount(words[keep], minlength=n)*interval
    active = keep & voiced
    ids = words[active]
    half = ids*2+(voiced_rank(ids) >= .5)
    count = np.bincount(half, minlength=2*n)
    total = np.bincount(half, weights=pitch[active], minlength=2*n)
    return np.column_stack([duration, (total/count.clip(min=1)).reshape(n, 2), count.reshape(n, 2)])


@torch.inference_mode()
def base_features(net, frames, words, silence):
    """Measure the uncorrected acoustic network on its text-only frame clock."""
    x = np.insert(frames, frames.shape[1]-2, 0., axis=1)
    data = torch.as_tensor(x, device=next(net.parameters()).device)[None]
    valid = torch.ones(data.shape[:2], dtype=torch.bool, device=data.device)
    pitch, voice = net(data, valid, pitch_only=True)
    from inference.models.vocoder import STEP, RATE
    rows = summarize(words, frames[:, 2] != silence, pitch[0].cpu().numpy(),
                     (voice[0] > 0).cpu().numpy(), 1000*STEP/RATE)
    return torch.tensor(rows, dtype=torch.float32)
