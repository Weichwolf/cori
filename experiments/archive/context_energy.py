#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Predict vowel onset, centre and release levels from text and adjacent phones."""

import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.text import SILENCE, VOWELS, WORD, phone
from experiments.archive.breath import levels
from training.corpus.alignment_io import load_pcm, read_tier
from inference.frontend.lexical_stress import load
from experiments.archive.phone_envelope import RESERVED
from inference.frontend.lexicon import phrase_parts
from experiments.archive.vowel_pitch import FRACTIONS


def features(word, index, count, rank, size, primary, left, vowel, right, width):
    position = min(index,3),min(count-1-index,3)
    stress = "?" if primary is None else "+" if primary==rank else "-"
    duration = min(8,round(width*40))
    return ("bias","v"+vowel,"l"+left,"r"+right,"w"+word,
            "lv"+left+"_"+vowel,"vr"+vowel+"_"+right,
            f"i{position[0]}",f"j{position[1]}",f"n{min(10,count)}",
            f"p{min(3,rank)}_{min(3,size-rank-1)}","s"+stress,
            "sv"+stress+vowel,f"d{duration}",f"dv{duration}_{vowel}",
            f"end{position[1]}_{min(2,size-rank-1)}",f"wp{rank}_{word}")


def predict(model, terms):
    estimate = [0.,0.,0.]
    for key in terms:
        if key in model:
            for i,value in enumerate(model[key]):
                estimate[i] += value
    return estimate


def observations(corpus,model,stress, *, pitch_features=None):
    rows = json.loads((corpus/"clips.json").read_bytes())
    if not rows or any(r["role"]!="inventory" or r["track"] in RESERVED for r in rows):
        raise ValueError("Expected inventory chapters only")
    cache = {}
    for row in rows:
        if row["track"]>30:
            continue
        path = corpus/"textgrids"/(row["id"]+".TextGrid")
        words = [(a,b,w) for a,b,w in read_tier(path,"words") if WORD.fullmatch(w)]
        sounds = [(a,b,phone(label) or SILENCE) for a,b,label in read_tier(path,"phones")]
        labels = [SILENCE,*[p for _,_,p in sounds],SILENCE]
        vowels = [(a,b,i) for i,(a,b,p) in enumerate(sounds,1) if p[0] in VOWELS]
        if not vowels:
            continue
        samples = load_pcm(corpus/"decoded",row["track"],cache)
        times = [round((row["offset_seconds"]+a+(b-a)*t)*RATE)
                 for a,b,_ in vowels for t in FRACTIONS]
        if pitch_features:
            from experiments.archive.expressive_midi import sampled_pitch
            hz = sampled_pitch(samples,np.array(times)).reshape(-1,3)
        else:
            db = levels(samples,np.array(times)).reshape(-1,3)
            median = np.median(db[:,1])
        expected = []
        for part in phrase_parts(row["text"],model.get("linked_commas",()),model.get("trailing_commas",())):
            tokens = WORD.findall(part)
            expected.extend((w,i,len(tokens)) for i,w in enumerate(tokens))
        matcher = SequenceMatcher(None,[w for _,_,w in words],[w for w,_,_ in expected],autojunk=False)
        for x,y,n in matcher.get_matching_blocks():
            for j in range(n):
                start,end,w = words[x+j]
                _,index,count = expected[y+j]
                group = [k for k,(a,b,i) in enumerate(vowels) if start<=(a+b)/2<end]
                primary = stress.get((w,len(group)))
                for rank,k in enumerate(group):
                    a,b,i = vowels[k]
                    if pitch_features:
                        if b-a<.04 or min(hz[k])<125 or max(hz[k])>335:
                            continue
                        terms = pitch_features(w,index,count,rank,len(group),primary,*labels[i-1:i+2],b-a)
                        yield row["track"],terms,1200*np.log2(hz[k,[0,2]]/hz[k,1])
                    elif b-a>=.04 and db[k,1]>-52:
                        terms = features(w,index,count,rank,len(group),primary,*labels[i-1:i+2],b-a)
                        yield row["track"],terms,db[k]-median


def fit(rows):
    from scipy.sparse import csr_matrix,diags,eye
    from scipy.sparse.linalg import spsolve

    counts = Counter(term for _,terms,_ in rows for term in terms)
    keys = {k:i for i,(k,n) in enumerate(counts.most_common(2500)) if n>=30}
    indices = [[keys[t] for t in terms if t in keys] for _,terms,_ in rows]
    offsets = np.cumsum([0,*map(len,indices)])
    x = csr_matrix((np.ones(offsets[-1]),np.concatenate(indices),offsets),
                   shape=(len(rows),len(keys)))
    y = np.array([db for _,_,db in rows])
    weights = np.ones(len(rows))
    for _ in range(3):
        xt = x.T@diags(weights)
        params = spsolve((xt@x+20*eye(len(keys))).tocsc(),xt@y)
        weights = 3/np.maximum(3,np.mean(abs(y-x@params),axis=1))
    # Store tenths of a dB as used by the vowel profile compiler.
    return {k:np.rint(10*params[i]).astype(int).tolist() for k,i in keys.items()}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    model = json.loads((args.source/"phrase-model.json").read_bytes())
    rows = list(observations(args.corpus,model,load(args.source/"stress.dict")))
    tracks = sorted({track for track,_,_ in rows})
    if tracks!=model["breath"]["tracks"]:
        raise ValueError("Context and baseline training chapters differ")
    result = fit(rows)
    with args.output.open("x") as stream:
        json.dump(result,stream,ensure_ascii=False,separators=(",",":"))
    print(len(rows),"vowels",len(result),"features",args.output.stat().st_size,"bytes")
