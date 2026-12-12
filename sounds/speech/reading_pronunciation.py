# SPDX-License-Identifier: GPL-3.0-only
"""Recover phones supported by repeated inventory alignments."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from bank import SILENCE
from control_data import check
from control_net import VALID
from speech import read_lexicon


def counts(work):
    result = defaultdict(Counter)
    for name, spans in json.loads((work/"clause-units.json").read_bytes()).items():
        track = int(name.split("-")[0])
        check(dict(id=name, track=track, role="inventory"))
        if track in VALID:
            continue
        with np.load(work/"control-all"/(name+".npz")) as row:
            labels, onset = row["labels"].tolist(), row["onset"]
        for _, _, i, j, words, *_ in spans:
            starts = np.flatnonzero(onset[i:j])+i
            for word, start, end in zip(words, starts, [*starts[1:], j], strict=True):
                phones = tuple(p for p in labels[start:end] if p != SILENCE)
                result[word][phones] += 1
    return result


def recover(word, original, variants):
    """Restore a weak onset, dental fricatives, final velars and dropped stops."""
    phones, count = variants.most_common(1)[0]
    if count < 6 or count*3 < 2*variants.total() or phones == original:
        return original
    if word.startswith(("a", "e")) and phones == ("ə",)+original:
        return phones
    pos = 0
    for i, phone in enumerate(phones):
        old = original[pos] if pos < len(original) else None
        if old == phone or (old, phone) in {("t", "θ"), ("d", "ð")} and "th" in word:
            pos += 1
        elif old == "n" and phone == "ŋ" and i == len(phones)-1 and word.endswith("ng"):
            pos += 1
        elif phone not in {"k", "t", "d"} or i < len(phones)-2:
            return original
    return phones if pos == len(original) else original


def restore_glides(lex, changes):
    """Realize dictionary labialization using the reader's supported /w/ phone."""
    from labial import expand
    for word in lex.rounded:
        phones = changes.get(word, lex[word])
        expanded = expand(word, phones, lex)
        if expanded != phones:
            changes[word] = expanded
    # The singular dictionary entry drops intervocalic /r/ retained by the plural.
    if changes.get("squirrel") == ("s", "k", "w", "ɪ", "ə", "l"):
        changes["squirrel"] = ("s", "k", "w", "ɪ", "ɹ", "ə", "l")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "checkpoint", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--glides", action="store_true")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    lex = read_lexicon(args.work/"hard20/pronunciation.dict")
    changes = {}
    for word, variants in counts(args.work).items():
        if word in lex:
            phones = recover(word, lex[word], variants)
            if args.glides and word == "amiable":
                # The dictionary gives both onsets equal weight.
                preferred = ("ej",)+lex[word][1:]
                if variants[preferred] >= max(6, variants.total()*2/3):
                    phones = preferred
            if phones != lex[word] and set(phones) <= state["vocab"].keys():
                changes[word] = phones
    if args.glides:
        restore_glides(lex, changes)
        changes = {w:p for w,p in changes.items() if set(p) <= state["vocab"].keys()}
    state["pronunciations"] = changes
    args.output.mkdir()
    torch.save(state, args.output/"attention.pt")
    print(len(changes), "variants")
