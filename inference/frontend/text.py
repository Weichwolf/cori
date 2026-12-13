# SPDX-License-Identifier: GPL-3.0-only
"""Normalize text and IPA for the neural reader."""

import re
import unicodedata


SILENCE = "#"


WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


PAUSE = re.compile(r"[.,;:!?—]+")


WIFI = re.compile(r"\bwi[\s\-‐‑]fi\b",re.IGNORECASE)


INITIALISMS = re.compile(r"\b(?:USB|GPS|PDF|URL)\b")


VOWELS = frozenset("aeiouæɪɛɜəɐʌʊɔɒɑʉɘɨɞɶɯøɵʏœɚɝ")


SONORANTS = frozenset("lmnŋɲɹwj")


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
