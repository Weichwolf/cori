#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Learn pronunciations conditioned on position within a spoken phrase."""

import argparse
from bisect import bisect_left
from collections import Counter,defaultdict
import json
from pathlib import Path

from inference.frontend.text import WORD, SILENCE, phone
from training.corpus.alignment_io import read_tier
from experiments.archive.phone_envelope import RESERVED
from inference.frontend.lexicon import phrase_parts
from experiments.archive.speech import read_voice


def observations(text,grid,model):
    tokens = []
    for part in phrase_parts(text,model.get("linked_commas",()),model.get("trailing_commas",())):
        words = WORD.findall(part)
        tokens.extend((w,i==0) for i,w in enumerate(words))
    aligned = [(a,b,w) for a,b,w in read_tier(grid,"words") if WORD.fullmatch(w)]
    if [t[0] for t in tokens]!=[x[2] for x in aligned]:
        return
    sounds = read_tier(grid,"phones")
    centres = [(a+b)/2 for a,b,_ in sounds]
    for (w,initial),(a,b,_) in zip(tokens,aligned,strict=True):
        first,last = bisect_left(centres,a),bisect_left(centres,b)
        labels = tuple(phone(x[2]) for x in sounds[first:last])
        if labels and None not in labels and SILENCE not in labels:
            yield w,initial,labels


def select(groups,bank):
    forms = {}
    for word,(inside,initial) in groups.items():
        if min(inside.total(),initial.total())<40:
            continue
        old = tuple(bank["observed_pronunciations"].get(word,()))
        for name,counts,other in (("inside",inside,initial),("initial",initial,inside)):
            labels,n = counts.most_common(1)[0]
            if labels==old or not old or word in bank.get("context_pronunciations",{}):
                continue
            if n/counts.total()>=.6 and other[labels]/other.total()<=.25:
                forms.setdefault(word,{})[name] = labels
    return forms


def train(corpus,bank,*,verbose=False):
    rows = json.loads((corpus/"clips.json").read_bytes())
    if not rows or any(r["role"]!="inventory" or r["track"] in RESERVED for r in rows):
        raise ValueError("Expected inventory recordings only")
    groups = defaultdict(lambda:(Counter(),Counter()))
    tracks = set()
    for row in rows:
        if row["track"]>30:
            continue
        tracks.add(row["track"])
        grid = corpus/"textgrids"/(row["id"]+".TextGrid")
        for word,initial,labels in observations(row["text"],grid,bank["phrase_model"]):
            groups[word][initial][labels] += 1
    forms = select(groups,bank)
    if verbose:
        for word,variants in forms.items():
            for name,labels in variants.items():
                print(word,name,labels,[(group[labels],group.total()) for group in groups[word]])
    return dict(tracks=sorted(tracks),forms=forms)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus","source","output"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    bank = read_voice(args.source)
    model = bank["phrase_model"]
    model["phrase_forms"] = train(args.corpus,bank,verbose=True)
    print(model["phrase_forms"])
    with args.output.open("x") as out:
        json.dump(model,out,ensure_ascii=False,separators=(",",":"))
