#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure matched vowel durations independently of whole-word timing."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from inference.frontend.text import VOWELS, WORD, phone
from training.corpus.alignment_io import read_tier
from inference.frontend.lexicon import phrase_parts


def aligned(path):
    sounds = [(a,b,p) for a,b,label in read_tier(path,"phones")
              if (p:=phone(label)) and p[0] in VOWELS]
    for first,last,word in read_tier(path,"words"):
        if WORD.fullmatch(word):
            yield word,[(p,round(1000*(b-a))) for a,b,p in sounds if first<=(a+b)/2<last]


def measure(folder,variant):
    grids = folder/"audit/grids" if (folder/"audit/grids").is_dir() else folder/"grids"
    groups = defaultdict(list)
    total = 0
    for lab in sorted((folder/"synth/cori").glob(f"*--{variant}.lab")):
        case = lab.stem.split("--")[0]
        actual = aligned(grids/f"{lab.stem}.TextGrid")
        original = aligned(grids/f"{case}--original.TextGrid")
        words = [(word,i==len(tokens)-1) for part in phrase_parts(lab.read_text())
                 if (tokens:=WORD.findall(part)) for i,word in enumerate(tokens)]
        for (word,end),(source,left),(spoken,right) in zip(words,original,actual,strict=True):
            if word!=source or word!=spoken:
                raise ValueError(f"Unmatched words in {case} at {word}")
            total += len(left)
            if len(left)!=len(right):
                continue
            for i,((p,a),(q,b)) in enumerate(zip(left,right)):
                if p!=q:
                    continue
                groups["all"].append((a,b))
                if end and len(left)>1:
                    if i==0:
                        groups["final_word_first_vowel"].append((a,b))
                    if i==len(left)-1:
                        groups["final_word_last_vowel"].append((a,b))
    if not groups:
        raise ValueError("No comparable vowels")
    result = {"reference_vowels":total}
    for group,rows in groups.items():
        a,b = np.array(rows).T
        result[group] = dict(count=len(rows),original_mean_ms=round(float(a.mean()),2),
                             replay_mean_ms=round(float(b.mean()),2),
                             mean_absolute_ms=round(float(abs(a-b).mean()),2),
                             median_absolute_ms=float(np.median(abs(a-b))))
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation",type=Path)
    parser.add_argument("variant")
    args = parser.parse_args()
    print(json.dumps(measure(args.evaluation,args.variant),indent=2))
