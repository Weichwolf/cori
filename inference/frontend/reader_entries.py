# SPDX-License-Identifier: GPL-3.0-only
"""Reviewed UK alignment entries with missing medial r or shifted stem vowels."""

# Match complete normalized entries. Reduced forms remain valid for alignment.
_ENTRIES = {
    "patented": ("p ə t ɛ n t ɪ d", "p ej t ə n t ɪ d"),
    "faceted": ("f ə s iː t ɪ d", "f a s ɪ t ɪ d"),
    "facets": ("f ej s ɪ t s", "f a s ɪ t s"),
    "rural": ("ɹ ɒː ɫ̩", "ɹ ʊ ɹ ə l"),
    "mural": ("m ʊ ə l", "m j ʊ ɹ ə l"),
    "plural": ("p l ʊ ə l", "p l ʊ ɹ ə l"),
    "neural": ("ɲ ʊ ə l", "n j ʊ ɹ ə l"),
    "general": ("dʒ ɛ n ə l", "dʒ ɛ n ə ɹ ə l"),
    "liberal": ("l ɪ b ə l", "l ɪ b ə ɹ ə l"),
    "mineral": ("m ɪ n ə l", "m ɪ n ə ɹ ə l"),
    "central": ("s ɛ n tʃ ə l", "s ɛ n t ɹ ə l"),
    "cathedral": ("k ə θ iː d ə l", "k ə θ iː d ɹ ə l"),
    "spectral": ("s p ɛ k t ə l", "s p ɛ k t ɹ ə l"),
    "spiral": ("s p aj ə l", "s p aj ɹ ə l"),
    "viral": ("v aj ə l", "v aj ɹ ə l"),
    "oral": ("ɒ ə l", "ɒː ɹ ə l"),
    "floral": ("f l ɒː ə l", "f l ɒː ɹ ə l"),
    "coral": ("k ɒ ə l", "k ɒ ɹ ə l"),
    "moral": ("m ɒ ə l", "m ɒ ɹ ə l"),
    "immoral": ("ɪ m ɒ ə l", "ɪ m ɒ ɹ ə l"),
}

READINGS = {word: (tuple(old.split()), tuple(new.split())) for word, (old, new) in _ENTRIES.items()}
