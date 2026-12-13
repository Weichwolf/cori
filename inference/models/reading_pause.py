#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Estimate pauses from punctuation, paragraph breaks and nearby text."""

import re


from inference.frontend.text import WORD
from inference.frontend.lexical_features import lexical, SYLLABLE
from inference.frontend.lexicon import phrase_parts

PARAGRAPH = re.compile(r"^[^\w\n]*\n[^\w\n]*\n")
MARKS = ",.;:!?"


def examples(text,aligned,model):
    parts = phrase_parts(text,model.get("linked_commas",()),model.get("trailing_commas",()))
    words = [w for part in parts for w in WORD.findall(part)]
    if [w for _,_,w in aligned]!=words:
        return
    i = 0
    for j,part in enumerate(parts):
        seq = WORD.findall(part)
        i += len(seq)
        if not seq or i==len(words):
            continue
        mark = parts[j+1]
        if len(mark)!=1 or mark not in MARKS:
            continue
        gap = round(1000*(aligned[i][0]-aligned[i-1][1]))
        if 0<=gap<=3500:
            yield mark,seq,words[i],bool(PARAGRAPH.match(parts[j+2])),gap


def features(mark,words,after):
    n = len(words)
    syllables = sum(max(1,len(SYLLABLE.findall(w))) for w in words)
    result = [1.,min(n,12)/6,min(syllables,20)/10,n==1,n==2,n<=4,
              len(words[-1])<=3,min(len(words[-1]),10)/5]
    if mark==",":
        result += lexical(words[-1])+lexical(words[0])+lexical(after)
        result += [after==w for w in ("and","but","which","who","that","when","as","i","he","she")]
    return result


def predict(model,mark,words,after,default):
    weights = model["weights"].get(mark)
    if not weights or not words or (mark=="," and not after):
        return default
    value = sum(w*x for w,x in zip(weights,features(mark,words,after),strict=True))
    if mark=="," and "comma_terms" in model:
        value += sum(model["comma_terms"].get(key,0) for key in terms(words,after))
    return max(60,min(1600,round(value)))


def terms(words,after):
    return ("a"+words[0],"b"+words[-1],"c"+after,
            "s"+words[0] if len(words)==1 else "multi")
