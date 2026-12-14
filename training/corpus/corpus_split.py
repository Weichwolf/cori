# SPDX-License-Identifier: GPL-3.0-only
"""Map local audiobook track numbers to disjoint corpus IDs and roles."""

TRACK_OFFSETS = {"frankenstein": 0, "guide-to-men": 100,
                 "war-of-the-worlds": 200, "black-beauty": 300}
HOLDOUT = frozenset({6, 13, 22})
RESERVED = {
    "guide-to-men": (103, 109),
    "war-of-the-worlds": (203, 218),
    "black-beauty": (305, 337),
}
WILLOWS_OFFSET = 400
WILLOWS_DEVELOPMENT = frozenset({411, 412})
SECRET_AGENT_OFFSET = 500
SECRET_AGENT_DEVELOPMENT = frozenset(range(511, 516))
SCARLET_LETTER_OFFSET = 600
SCARLET_LETTER_DEVELOPMENT = frozenset(range(601, 628))
SEACOLE_OFFSET = 700
SEACOLE_DEVELOPMENT = frozenset(range(715, 720))
PICTURES_OFFSET = 800
PICTURES_DEVELOPMENT = frozenset(range(821, 826))
CAROL_OFFSET = 900
CAROL_DEVELOPMENT = frozenset(range(901, 906))
EXCLUDED = HOLDOUT.union(*RESERVED.values(), WILLOWS_DEVELOPMENT, SECRET_AGENT_DEVELOPMENT,
                         SCARLET_LETTER_DEVELOPMENT, SEACOLE_DEVELOPMENT, PICTURES_DEVELOPMENT, CAROL_DEVELOPMENT)


def source_role(book, track):
    """Classify a one-based track number from the original edition."""
    return "holdout" if TRACK_OFFSETS[book] + track in EXCLUDED else "inventory"
