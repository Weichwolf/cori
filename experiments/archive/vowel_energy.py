#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Learn vowel dynamics from inventory chapters for MIDI breath control."""

from bisect import bisect_left
from collections import defaultdict
from difflib import SequenceMatcher
import json

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, WORD, phone
from experiments.archive.breath import levels
from experiments.archive.vowel_pitch import FRACTIONS, keys


def train(corpus,model):
    from training.corpus.alignment_io import load_pcm, read_tier
    from experiments.archive.phone_envelope import RESERVED
    from inference.frontend.lexicon import phrase_parts

    rows = json.loads((corpus/"clips.json").read_bytes())
    if any(r["role"]!="inventory" or r["track"] in RESERVED for r in rows):
        raise ValueError("Expected inventory chapters only")
    tracks = set()
    profiles = defaultdict(list)
    cache = {}
    for row in rows:
        if row["track"]>30:
            continue
        tracks.add(row["track"])
        path = corpus/"textgrids"/(row["id"]+".TextGrid")
        words = [(a,b,w) for a,b,w in read_tier(path,"words") if WORD.fullmatch(w)]
        vowels = [(a,b,p) for a,b,label in read_tier(path,"phones")
                  if (p:=phone(label)) and p[0] in VOWELS]
        if not vowels:
            continue
        centres = [(a+b)/2 for a,b,_ in vowels]
        expected = []
        for clause in phrase_parts(row["text"],model.get("linked_commas",()),
                                   model.get("trailing_commas",())):
            tokens = WORD.findall(clause)
            expected.extend((word,i,len(tokens)) for i,word in enumerate(tokens))
        pcm = load_pcm(corpus/"decoded",row["track"],cache)
        times = [round((row["offset_seconds"]+a+(b-a)*t)*RATE)
                 for a,b,_ in vowels for t in FRACTIONS]
        energy = levels(pcm,np.array(times)).reshape(-1,len(FRACTIONS))
        reference = np.median(energy[:,1])
        match = SequenceMatcher(None,[w for _,_,w in words],[w for w,_,_ in expected],autojunk=False)
        for first,second,size in match.get_matching_blocks():
            for offset in range(size):
                start,stop,_ = words[first+offset]
                _,index,count = expected[second+offset]
                left,right = bisect_left(centres,start),bisect_left(centres,stop)
                for k in range(left,right):
                    a,b,p = vowels[k]
                    if b-a<.040 or energy[k,1]<-52:
                        continue
                    key = keys(index,count,k-left,right-left,p,b-a)[1]
                    profiles[key].append(energy[k]-reference)
    if not profiles:
        raise ValueError("No aligned inventory vowels")
    print(sum(map(len,profiles.values())),"inventory vowels")
    return dict(tracks=sorted(tracks),vowels={
        k:np.rint(10*np.median(rows,axis=0)).astype(int).tolist()
        for k,rows in sorted(profiles.items()) if len(rows)>=30})


if __name__=="__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    result = train(args.corpus,json.loads((args.bank/"phrase-model.json").read_bytes()))
    with args.output.open("x") as stream:
        json.dump(result,stream,separators=(",",":"))
