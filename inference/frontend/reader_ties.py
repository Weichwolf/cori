# SPDX-License-Identifier: GPL-3.0-only
"""Reviewed alternatives for tied UK alignment entries in spoken English."""

# First-listed alignment form, preferred reading. Both must be present
# with the same winning weight. Keep homographs such as "bow" contextual.
READINGS = {
    "ache": (("ej", "tʃ"), ("ej", "k")),
    "acre": (("ɑː", "k", "ə"), ("ej", "k", "ə")),
    "blooming": (("b", "l", "ʊ", "m", "ɪ", "ŋ"), ("b", "l", "ʉː", "m", "ɪ", "ŋ")),
    "boxed": (("b", "ɑː", "k", "s", "t"), ("b", "ɒ", "k", "s", "t")),
    "champ": (("ʃ", "a", "m", "p"), ("tʃ", "a", "m", "p")),
    "chaps": (("ʃ", "a", "p", "s"), ("tʃ", "a", "p", "s")),
    "earths": (("ɜː", "f", "s"), ("ɜː", "θ", "s")),
    "fang": (("f", "ɒ", "ŋ"), ("f", "a", "ŋ")),
    "glen": (("ɡ", "l", "ɪ", "n"), ("ɡ", "l", "ɛ", "n")),
    "loathe": (("l", "əw", "v"), ("l", "əw", "ð")),
    "nun": (("n", "ʊ", "n"), ("n", "ʌ", "n")),
    "paintings": (("p", "ej", "n", "t", "ɪ", "n", "z"), ("p", "ej", "n", "t", "ɪ", "ŋ", "z")),
    "pens": (("p", "ɪ", "n", "z"), ("p", "ɛ", "n", "z")),
    "posh": (("p", "əw", "ʃ"), ("p", "ɒ", "ʃ")),
    "pram": (("p", "ɹ", "ɑː", "m"), ("p", "ɹ", "a", "m")),
    "sin": (("s", "iː", "n"), ("s", "ɪ", "n")),
    "spoof": (("s", "p", "ʊ", "f"), ("s", "p", "ʉː", "f")),
    "swings": (("s", "w", "ɪ", "n", "z"), ("s", "w", "ɪ", "ŋ", "z")),
}
