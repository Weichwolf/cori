# SPDX-License-Identifier: GPL-3.0-only
"""Check selected dictionary ties against relatives, live IPA and the installed reader."""

import argparse
from pathlib import Path

import torch

from inference.cli import FALLBACK, WORK, load_network, pronounce
from inference.frontend.lexicon import extend_uk, read_lexicon
from inference.frontend.reader_ties import READINGS


# The shorter word, longer word and expected inflectional suffix.
FAMILIES = (
    ("ache", "aches", "s"), ("acre", "acres", "z"), ("bloom", "blooming", "ɪ ŋ"),
    ("box", "boxed", "t"), ("champ", "champs", "s"), ("chap", "chaps", "s"),
    ("earth", "earths", "s"), ("fang", "fangs", "z"), ("glen", "glens", "z"),
    ("loathe", "loathed", "d"), ("nun", "nuns", "z"), ("painting", "paintings", "z"),
    ("pen", "pens", "z"), ("posh", "posher", "ə"), ("pram", "prams", "z"),
    ("sin", "sins", "z"), ("spoof", "spoofed", "t"), ("swing", "swings", "z"),
)


def audit(dictionary, model):
    lexicon = read_lexicon(dictionary)
    if lexicon.reader_ties != READINGS:
        raise ValueError("Dictionary does not reproduce the reviewed ties")
    live = {}
    extend_uk(live, sorted(READINGS))
    state = torch.load(model, weights_only=True, map_location="cpu")
    net = load_network(state)
    vocab = state["vocab"]
    reverse = {i: p for p, i in vocab.items()}
    resolved = {}
    for word, (original, preferred) in READINGS.items():
        ipa = tuple(FALLBACK.get(p, p) for p in live[word])
        features, _ = pronounce(word, lexicon, vocab, True, variants=state.get("pronunciations"),
                                roles=getattr(net, "roles", None), forms=getattr(net, "forms", None))
        actual = tuple(reverse[i] for i in features[1:-1, 2])
        if lexicon[word] != original or ipa != preferred or actual != preferred:
            raise ValueError(f"{word} differs in dictionary, live IPA or reader")
        resolved[word] = actual
    checked = set()
    for stem, form, ending in FAMILIES:
        base = resolved.get(stem, lexicon[stem])
        if (*base, *ending.split()) != resolved.get(form, lexicon[form]):
            raise ValueError(f"Unmatched stem for {stem} and {form}")
        checked.update({stem, form} & resolved.keys())
    if checked != resolved.keys():
        raise ValueError("Missing family evidence")
    print(len(checked), "ties verified against UK IPA, family and reader")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dictionary", type=Path, default=WORK/"hard20/pronunciation.dict")
    parser.add_argument("--model", type=Path, default=WORK/"neural/neural.pt")
    audit(**vars(parser.parse_args()))
