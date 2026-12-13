# SPDX-License-Identifier: GPL-3.0-only
"""Length-bucketed intact reading units. A negative index denotes loss-free padding."""

from collections import defaultdict
import json

import numpy as np
import torch

from inference.frontend.text import SILENCE
from inference.frontend.clauses import word_features
from training.corpus.control_data import check
from inference.playback.wav import HOP


class Batches:
    def __init__(self, groups, device):
        self.device = device
        self.groups = {k: torch.tensor(group, device=device) for k, group in groups.items()}
        self.choices = [k for k, group in groups.items() for _ in group]
        if not self.choices:
            raise ValueError("No intact reading units")

    def sample(self, budget, rng):
        width = self.choices[rng.integers(len(self.choices))]
        group = self.groups[width]
        ids = torch.randint(len(group), (max(1, budget//width),), device=self.device)
        start, length = group[ids].unbind(1)
        clock = torch.arange(width, device=self.device)
        return torch.where(clock < length[:, None], start[:, None]+clock, -1)


def reading_ranges(spans, lengths, sentences):
    """Merge contiguous clauses within a single recording, never across skipped phones."""
    start = size = 0
    previous = None
    for span, length in zip(spans, lengths, strict=True):
        if previous is not None and (not sentences or previous[5] in ".!?" or
                                     previous[1] != span[0] or previous[3] != span[2]):
            yield start, size
            start += size
            size = 0
        size += length
        previous = span
    if size:
        yield start, size


def load(folder, units, device, validation, mels=None, stress=None, sentences=False, join_validation=False,
         revise=None, *, vocabulary=None, selected_tracks=None):
    from inference.models.control_frames import context, expand
    records = json.loads(units.read_bytes())
    if selected_tracks is not None:
        records = {name: spans for name, spans in records.items()
                   if int(name.partition("-")[0]) in selected_tracks}
    vocab = {SILENCE: 1} if vocabulary is None else vocabulary
    validation_tracks = () if validation is None else validation
    for name in sorted(records):
        track = int(name.split("-")[0])
        check(dict(track=track, id=name, role="inventory"))
        if vocabulary is None and track not in validation_tracks:
            with np.load(folder/(name+".npz")) as row:
                for p in row["labels"].tolist():
                    if p != "?":
                        vocab.setdefault(p, len(vocab)+1)
    groups = [defaultdict(list), defaultdict(list)]
    offset = 0
    xs, audio = [], []
    for name, spans in sorted(records.items()):
        held = int(name.split("-")[0]) in validation_tracks
        group = groups[held]
        lengths = []
        with np.load(folder/(name+".npz")) as row:
            labels, onset, idx = row["labels"].tolist(), row["onset"], row["idx"]
            pitch = row["f0"]
            if mels is None:
                waveform = row["x"]
            else:
                mel = np.load(mels/(name+".npy"))
        if revise is not None:
            revise(labels, onset, spans)
        phones = context(labels, onset, vocab)
        for a,b,i,j,words,mark,prev in spans:
            if "?" in labels[i:j] or not 0 <= a < b <= len(idx) or not 0 <= i < j <= len(labels):
                raise ValueError("Invalid aligned unit")
            ids = onset[i:j].cumsum()-1
            if ids[0] != 0 or ids[-1]+1 != len(words):
                raise ValueError("Invalid word alignment")
            features = np.column_stack([phones[i:j], word_features(words, mark, prev)[ids]])
            if stress is not None:
                from inference.frontend.clauses import stress_features
                extra = stress_features(words, labels[i:j], onset[i:j], stress)
                features = np.column_stack([features, extra])
            if mels is None:
                selected = slice(a, b)
                audio.append(waveform[a*HOP:b*HOP].astype(np.float16))
            else:
                from inference.models.vocoder import STEP, RATE
                interval = STEP*100/RATE
                left, right = np.ceil(np.array([a, b])/interval).astype(int)
                right = min(right, len(mel))
                selected = np.floor(np.arange(left, right)*interval).astype(int).clip(a, b-1)
                audio.append(mel[left:right].flatten())
                a, b = left, right
            counts = np.bincount(idx[selected]-i, minlength=j-i)
            x = expand(features, counts)
            xs.append(np.column_stack([x, pitch[selected]]).astype(np.float16))
            lengths.append(b-a)
        for start, size in reading_ranges(spans, lengths, sentences and (not held or join_validation)):
            group[((size+31)//32)*32].append((offset+start, size))
        offset += sum(lengths)
    print("intact units", [sum(map(len, g.values())) for g in groups], offset, "frames", flush=True)
    def tensor(values):
        return torch.from_numpy(np.concatenate(values)).to(device)
    train = Batches(groups[0], device)
    held = Batches(groups[1], device) if validation is not None else None
    return vocab, tensor(xs), tensor(audio).view(-1, HOP if mels is None else 80), train, held
