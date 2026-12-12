#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Shared storage, phone and MIDI conventions for the speech bank."""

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
SILENCE = "#"
CHANNEL = 2
# A sample occupies a 72-byte header, its PCM pages and one terminal page.
PAGE_BYTES = 528
HEADER_BYTES = 72
PAGES_PER_CATALOGUE_ALIGNMENT = 32
VOICED_FADE_HALF = round(.005 * RATE)
CONSONANT_FADE_HALF = round(.0025 * RATE)
CLAUSE_EDGE_SECONDS = .021
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
PAUSE = re.compile(r"[.,;:!?—]+")
WIFI = re.compile(r"\bwi[\s\-‐‑]fi\b",re.IGNORECASE)
INITIALISMS = re.compile(r"\b(?:USB|GPS|PDF|URL)\b")
VOWELS = frozenset("aeiouæɪɛɜəɐʌʊɔɒɑʉɘɨɞɶɯøɵʏœɚɝ")
SONORANTS = frozenset("lmnŋɲɹwj")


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


def chunks(text):
    """Normalize punctuation and spell out digits for alignment and synthesis."""
    digits = "zero one two three four five six seven eight nine".split()
    text = INITIALISMS.sub(lambda match: " ".join(match.group()),text)
    text = WIFI.sub("wifi",text)
    text = (text.replace("’", "'").replace("æ", "ae").replace("œ", "oe")
            .replace("_", "").replace("—", ", ").replace("–", "-"))
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    return re.sub(r"\d+", lambda match: " " + " ".join(digits[int(d)] for d in match.group()) + " ",
                  text)


def phone(label):
    value = label.strip()
    if value in ("", "sil", "sp", "<eps>", SILENCE):
        return SILENCE
    if value in ("spn", "<unk>", "unk"):
        return None
    value = unicodedata.normalize("NFD", value)
    value = value.translate(str.maketrans("", "", "ˈˌʰʲʷ̪̚"))
    return {"c": "k", "ɟ": "ɡ", "ʎ": "l", "ɫ": "l", "ɾ": "t", "ɐ": "ʌ",
            "ɹ̩": "ə", "l̩": "l", "n̩": "n", "m̩": "m", "ɚ": "ə"}.get(value, value)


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
