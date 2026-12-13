#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Shared storage, phone and MIDI conventions for the speech bank."""

from inference.frontend.text import INITIALISMS, PAUSE, SILENCE, SONORANTS, VOWELS, WIFI, WORD, chunks, phone
from pathlib import Path
import re
import struct
import unicodedata

RATE = 44100
SL_LIMIT = 15_000_000
V1_LIMIT = 30_000_000
CATALOG_START = 42
CATALOG_COUNT = 24
FIRST_KEY = 8
KEY_COUNT = 128 - FIRST_KEY
CHANNEL = 2
# A sample occupies a 72-byte header, its PCM pages and one terminal page.
PAGE_BYTES = 528
HEADER_BYTES = 72
PAGES_PER_CATALOGUE_ALIGNMENT = 32
VOICED_FADE_HALF = round(.005 * RATE)
CONSONANT_FADE_HALF = round(.0025 * RATE)
CLAUSE_EDGE_SECONDS = .021


def matches_words(unit,index,boundaries):
    """Match each recorded word onset to its position in the requested phones."""
    if "word_mask" not in unit:
        return True
    bits = sum(1<<j for j,label in enumerate(unit["phones"][:-1])
               if label==SILENCE or index+j in boundaries)
    return bits==unit["word_mask"]


def join_weight(label):
    if label and label[0] in VOWELS:
        return 2.8
    if label and label[0] in SONORANTS:
        return 1.55
    return 1.0


def fade_half_width(label):
    return VOICED_FADE_HALF if join_weight(label)>1.0 else CONSONANT_FADE_HALF


def sample_bytes(frames):
    return ((HEADER_BYTES + frames * 2 + PAGE_BYTES - 1) // PAGE_BYTES + 1) * PAGE_BYTES


def sample_address(index):
    catalogue, note = divmod(index, KEY_COUNT)
    if not 0 <= catalogue < CATALOG_COUNT:
        raise ValueError("Speech bank exceeded the qualified MIDI address space")
    velocity = 97 + 2 * catalogue if catalogue < 8 else 104 + catalogue
    return CATALOG_START + catalogue, FIRST_KEY + note, velocity


def write_sample(path, pcm_bytes, key=None, rate=RATE):
    fmt = struct.pack("<HHIIHH", 1, 1, rate, rate * 2, 2, 16)
    chunks = [(b"fmt ", fmt)]
    if key is not None:
        # A WAV smpl chunk with the pitch of the only mapped MIDI key.
        smpl = struct.pack("<9I", 0, 0, round(1e9 / rate), key, 0, 0, 0, 0, 0)
        chunks.append((b"smpl", smpl))
    chunks.append((b"data", pcm_bytes))
    body = b"WAVE" + b"".join(kind + struct.pack("<I", len(data)) + data
                              for kind, data in chunks)
    Path(path).write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
