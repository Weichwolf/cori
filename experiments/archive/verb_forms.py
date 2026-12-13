# SPDX-License-Identifier: GPL-3.0-only
"""Resolve English heteronyms after an infinitive marker or auxiliary."""

BASE = {
    "read": "ɹ iː d", "lead": "l iː d", "use": "j ʉː z", "close": "k l əw z",
    "record": "ɹ ɪ k ɒː d", "present": "p ɹ ɪ z ɛ n t", "object": "ə b dʒ ɛ k t",
    "project": "p ɹ ə dʒ ɛ k t", "wind": "w aj n d", "live": "l ɪ v",
    "tear": "t ɛː", "house": "h aw z", "refuse": "ɹ ɪ f ʉː z",
    "desert": "d ɪ z ɜː t", "perfect": "p ə f ɛ k t", "excuse": "ɪ k s k ʉː z",
}
AUX = frozenset("can could shall should will would may might must do does did".split())
NEGATIVE = frozenset("can't cannot couldn't shouldn't won't wouldn't mustn't don't doesn't didn't".split())
ADVERBS = frozenset("not never ever also still often really always just even already".split())
SUBJECT = frozenset("i you we they he she it".split())


def verb_form(words, index):
    word = words[index]
    if word not in BASE or not index:
        return None
    prior = index-1
    while prior > 0 and words[prior] in ADVERBS:
        prior -= 1
    if prior == 1 and words[prior] in SUBJECT and words[0] in AUX | NEGATIVE:
        prior = 0
    head = words[prior]
    if head == "to" and prior and words[prior-1] in ("accustomed", "according"):
        return None
    if head == "to" or head in AUX or head in NEGATIVE:
        return BASE[word].split()
    if word == "read" and head in ("had", "have", "has", "been", "was", "were"):
        return ["ɹ", "ɛ", "d"]
    return None
