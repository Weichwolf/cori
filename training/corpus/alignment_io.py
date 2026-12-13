# SPDX-License-Identifier: GPL-3.0-only
"""Read word and phone alignments and normalized inventory PCM."""

import re

import numpy as np
from scipy.io import wavfile

RATE = 44100


TIER = re.compile(r"^\s*item \[\d+\]:", re.MULTILINE)


INTERVAL = re.compile(r'xmin\s*=\s*([-0-9.eE]+)\s+xmax\s*=\s*([-0-9.eE]+)\s+text\s*=\s*"([^"]*)"')


def read_tier(path, name):
    text = path.read_text(encoding="utf-8-sig")
    for tier in TIER.split(text):
        label = re.search(r'name\s*=\s*"([^"]*)"', tier)
        if label and label.group(1).endswith(name):
            return [(max(0.0, float(start)), max(0.0, float(end)), value)
                    for start, end, value in INTERVAL.findall(tier)]
    raise ValueError(f"Missing {name!r} tier in {path}")


def load_pcm(decoded, track, cache):
    if track not in cache:
        rate, samples = wavfile.read(decoded / f"{track:02}.wav", mmap=True)
        if rate != RATE or samples.ndim != 1 or samples.dtype != np.int16:
            raise ValueError("Expected mono 16-bit Cori PCM at 44.1 kHz")
        cache[track] = samples
    return cache[track]
