#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Estimate the speaker's typical phone spectra for sample selection."""

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.text import SILENCE, SONORANTS, VOWELS

WINDOW = round(.025 * RATE)
FFT_SIZE = 2048
FREQUENCIES = np.fft.rfftfreq(FFT_SIZE, d=1 / RATE)
MEL = 2595 * np.log10(1 + FREQUENCIES / 700)
KNOTS = np.linspace(2595 * np.log10(1 + 170 / 700), 2595 * np.log10(1 + 7300 / 700), 18)
FILTERS = np.array([
    np.maximum(0, np.minimum((MEL - low) / (mid - low), (high - MEL) / (high - mid)))
    for low, mid, high in zip(KNOTS, KNOTS[1:], KNOTS[2:])
])
TAPER = np.hanning(WINDOW)


def family(label):
    if not label or label == SILENCE:
        return SILENCE
    if label[0] in VOWELS:
        return "vowel"
    if label[0] in SONORANTS:
        return "sonorant"
    return "consonant"


class PhoneSpectra:
    def __init__(self, audio):
        self.audio = audio
        self.measure = lru_cache(maxsize=60000)(self.spectrum)
        self.sums = defaultdict(lambda: np.zeros(len(FILTERS)))
        self.counts = Counter()

    def spectrum(self, track, centre):
        signal = self.audio(track)
        left = centre - WINDOW // 2
        if left < 0 or left + WINDOW > len(signal):
            return np.zeros(len(FILTERS))
        power = np.abs(np.fft.rfft(signal[left:left + WINDOW] * TAPER, FFT_SIZE)) ** 2
        values = 10 * np.log10(np.maximum(1e-6, FILTERS @ power))
        return values - values.mean()

    def observe(self, track, centres, phones):
        for index, (centre, label) in enumerate(zip(centres, phones, strict=True)):
            if label in (None, SILENCE):
                continue
            before = family(phones[index - 1]) if index else SILENCE
            after = family(phones[index + 1]) if index + 1 < len(phones) else SILENCE
            vector = self.measure(track, centre)
            for key in ((label,), (label, before, "*"), (label, "*", after), (label, before, after)):
                self.sums[key] += vector
                self.counts[key] += 1

    def distance(self, entry):
        distances = []
        frames = (entry.start, *(entry.start + offset for offset in entry.anchors), entry.stop)
        for index, (label, frame) in enumerate(zip(entry.labels, frames, strict=True)):
            if label == SILENCE or self.counts[(label,)] < 12:
                continue
            before = family(entry.labels[index - 1]) if index else "*"
            after = family(entry.labels[index + 1]) if index + 1 < len(entry.labels) else "*"
            vector = self.sums[(label,)] / self.counts[(label,)]
            context = label, before, after
            if self.counts[context] >= 12:
                size = self.counts[context]
                vector = (vector * 40 + self.sums[context]) / (size + 40)
            error = self.measure(entry.track, frame) - vector
            distances.append(np.sqrt(np.mean(error ** 2)))
        return float(np.mean(distances)) if distances else 0.0
