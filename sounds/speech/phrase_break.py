#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Estimate internal phrase boundaries from clause text and inventory timings."""

from difflib import SequenceMatcher
import json
import math
import re

from bank import WORD

# Lexical indicators are deliberately non-exclusive.
GROUPS = tuple(set(row.split()) for row in (
    "a an the this that these those my your his her its our their some any every each no",
    "i we you he she it they one",
    "me us him her them myself yourself himself herself ourselves themselves",
    "who whom whose which what that where when how why",
    "and or nor but yet so for",
    "if as though although since because while until unless whether before after than",
    "of",
    "to",
    "in on at by for with from into upon without through between over under about against towards",
    "am is are was were be being been",
    "do does did have has had can could may might must ought shall should will would",
    "not very more most much only too never still also even",
))
SYLLABLE = re.compile("[aeiouy]+")


def lexical(word):
    flags = [int(word in group) for group in GROUPS]
    return [*flags,int(not any(flags)),int(word.endswith("ly")),int(word.endswith("ed")),
            int(word.endswith("ing")),int(word.endswith("s")),min(len(word),10)/5]


def features(words,i):
    left,right = words[:i],words[i:]
    syllables = [max(1,len(SYLLABLE.findall(w))) for w in words]
    a,b = sum(syllables[:i]),sum(syllables[i:])
    values = [1,min(a,20)/10,min(b,20)/10,min(a,b,15)/10,
              min(len(left),12)/6,min(len(right),12)/6,
              int(a>=12),int(b>=12),int(a<=4),int(b<=4)]
    for word in (left[-1],right[0],left[-2],right[1]):
        values.extend(lexical(word))
    return values


def training_rows(text,aligned,extract=features):
    from speech import phrase_parts

    words = []
    candidates = {}
    clauses = []
    for part in phrase_parts(text):
        clause = WORD.findall(part)
        if len(clause)>=4:
            clauses.append((len(words),clause))
        for i in range(2,len(clause)-1):
            candidates[len(words)+i] = (clause,i)
        words.extend(clause)
    match = SequenceMatcher(None,words,[w for _,_,w in aligned],autojunk=False)
    for i,j,n in match.get_matching_blocks():
        for start,clause in clauses:
            if i<=start and start+len(clause)<=i+n:
                pos = j+start-i
                gaps = [round(1000*(aligned[pos+k][0]-aligned[pos+k-1][1]))
                        for k in range(1,len(clause))]
                if min(gaps)>=0 and max(gaps)<=1000:
                    yield "clause",clause,gaps
        for offset in range(1,n):
            if i+offset not in candidates:
                continue
            gap = round(1000*(aligned[j+offset][0]-aligned[j+offset-1][1]))
            if 0<=gap<=1000:
                yield "boundary",extract(*candidates[i+offset]),gap


def examples(text,aligned):
    for kind,values,gap in training_rows(text,aligned):
        if kind=="boundary":
            yield values,gap


def observations(corpus,all_books=False,clauses=None,extract=features):
    from build_bank import read_tier
    from phone_envelope import RESERVED

    rows = json.loads((corpus/"clips.json").read_bytes())
    if not rows or any(r["role"]!="inventory" or r["track"] in RESERVED for r in rows):
        raise ValueError("Expected inventory chapters only")
    for row in rows:
        if not all_books and row["track"]>30:
            continue
        grid = corpus/"textgrids"/(row["id"]+".TextGrid")
        aligned = [(a,b,w) for a,b,w in read_tier(grid,"words") if WORD.fullmatch(w)]
        for kind,values,gap in training_rows(row["text"],aligned,extract):
            if kind=="boundary":
                yield row["track"],values,gap
            elif clauses is not None and row["track"]<=30:
                clauses.append((row["track"],values,gap))


def fit(x,gaps):
    import numpy as np
    from scipy.special import expit

    y = (gaps>=120).astype(float)
    beta = np.zeros(x.shape[1])
    penalty = np.full(len(beta),3.)
    penalty[0] = .01
    for _ in range(14):
        p = expit(x@beta)
        curvature = (x.T*(p*(1-p)))@x+np.diag(penalty)
        change = np.linalg.solve(curvature,x.T@(y-p)-penalty*beta)
        beta += change
        if np.max(abs(change))<1e-5:
            break
    return np.rint(beta*20).astype(int)


def train(corpus,all_books=False):
    import numpy as np
    from scipy.special import expit

    clauses = []
    rows = list(observations(corpus,all_books,clauses))
    if not rows:
        raise ValueError("No aligned clause interiors")
    tracks,x,gaps = map(np.array,zip(*rows))
    probabilities = np.zeros(len(rows))
    folds = []
    for fold in range(5):
        test = tracks%5==fold
        weights = fit(x[~test],gaps[~test])
        folds.append(weights)
        probabilities[test] = expit(x[test]@weights/20)
    # Compare both fits on the same unseen Frankenstein chapters.
    eligible = tracks<=30
    print(len(rows),"training boundaries",int(eligible.sum()),"validation boundaries",
          int((gaps[eligible]>=120).sum()),"long gaps")
    for threshold in (.10,.15,.20,.25,.30,.35,.40,.45,.50,.55,.60,.70):
        selected = gaps[eligible & (probabilities>=threshold)]
        if len(selected):
            print(threshold,len(selected),round(float(np.mean(selected>=120)),3),
                  np.percentile(selected,[25,50,75]).tolist())
    print("Clause validation",clause_report(clauses,folds))
    return dict(tracks=sorted(set(tracks.tolist())),weights=fit(x,gaps).tolist())


def probability(words,index,weights):
    score = sum(x*w for x,w in zip(features(words,index),weights,strict=True))/20
    return 1/(1+math.exp(-score))


def clause_report(clauses,folds,threshold=.6):
    """Check whether the strongest candidate locates a long pause in its clause."""
    selected = paused = located = 0
    for track,words,gaps in clauses:
        weights = folds[track%len(folds)]
        scores = [(probability(words,i,weights),i) for i in range(2,len(words)-1)]
        # Product of complements is a ranking heuristic. Adjacent candidates
        # share predictors and need not be statistically independent.
        if 1-math.prod(1-p for p,_ in scores)<threshold:
            continue
        _,index = max(scores,key=lambda pair:pair[0])
        selected += 1
        paused += max(gaps)>=120
        located += gaps[index-1]>=120
    return dict(clauses=len(clauses),selected=selected,paused=paused,located=located)


def lengthen(words,ranges,durations,model):
    """Spread expected boundary time over preceding words without inserting silence."""
    from bank import RATE

    extra = [0.]*len(words)
    for i in range(2,len(words)-1):
        p = probability(words,i,model["weights"])
        if p<=.02:
            continue
        frames = model["ms"]*.001*RATE*(p-.02)
        extra[i-1] += frames*.72
        extra[i-2] += frames*.28
    result = list(durations)
    for (start,last,_),add in zip(ranges,extra,strict=True):
        if add:
            ratio = 1+min(.24,add/sum(durations[start:last+1]))
            for k in range(start,last+1):
                result[k] = max(1,round(durations[k]*ratio))
    return result


if __name__=="__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--all-books",action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    model = train(args.corpus,args.all_books)
    with args.output.open("x") as stream:
        json.dump(model,stream,separators=(",",":"))
