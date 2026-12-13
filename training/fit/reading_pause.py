# SPDX-License-Identifier: GPL-3.0-only
"""Training entry points for the pause model."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from inference.frontend.text import WORD
from training.corpus.corpus_split import EXCLUDED as RESERVED
from inference.models.reading_pause import examples, features, predict, terms, MARKS


def observations(corpus,model,*,all_books=False):
    from training.corpus.alignment_io import read_tier

    clips = json.loads((corpus/"clips.json").read_bytes())
    if not clips or any(c["role"]!="inventory" or c["track"] in RESERVED for c in clips):
        raise ValueError("Expected inventory chapters only")
    for row in clips:
        if not all_books and row["track"]>30:
            continue
        path = corpus/"textgrids"/(row["id"]+".TextGrid")
        aligned = [(a,b,w) for a,b,w in read_tier(path,"words") if WORD.fullmatch(w)]
        for data in examples(row["text"],aligned,model):
            yield row["track"],*data


def fit(rows):
    grouped = defaultdict(list)
    for track,mark,words,after,paragraph,gap in rows:
        if not paragraph:
            grouped[mark].append((features(mark,words,after),gap))
    weights = {}
    for mark,data in grouped.items():
        if len(data)<60:
            continue
        x,y = map(np.array,zip(*data))
        penalty = np.full(x.shape[1],24.)
        penalty[0] = .001
        residual = y-np.median(y)
        for _ in range(12):
            w = 60/np.maximum(60,abs(residual))
            beta = np.linalg.solve((x.T*w)@x+np.diag(penalty),x.T@(w*y))
            residual = y-x@beta
        weights[mark] = np.rint(beta).astype(int).tolist()
    model = dict(tracks=sorted({r[0] for r in rows}),weights=weights)
    extra = [gap-predict(model,mark,words,after,0) for _,mark,words,after,paragraph,gap in rows
             if paragraph and mark=="." and mark in weights]
    if len(extra)>=20:
        model["paragraph"] = max(0,round(float(np.median(extra))))
    return model


def validate(rows):
    groups = defaultdict(list)
    for fold in range(5):
        train = [row for row in rows if row[0]%5!=fold]
        model = fit(train)
        buckets = defaultdict(list)
        for _,mark,words,_,_,gap in train:
            buckets[mark,min(len(words),10) if mark=="," else 0].append(gap)
        base = {k:np.median(v) for k,v in buckets.items()}
        for track,mark,words,after,paragraph,gap in rows:
            if track%5!=fold:
                continue
            prior = base[mark,min(len(words),10) if mark=="," else 0]
            estimate = predict(model,mark,words,after,prior)
            if paragraph and mark==".":
                estimate += model.get("paragraph",0)
            groups[mark,paragraph].append((prior-gap,estimate-gap))
    for key,errors in sorted(groups.items()):
        print(key,len(errors),np.round(np.mean(np.abs(errors),axis=0),2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","bank","output"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    model = json.loads((args.bank/"phrase-model.json").read_bytes())
    rows = list(observations(args.corpus,model))
    validate(rows)
    model["reading_pause"] = fit(rows)
    print(model["reading_pause"])
    with args.output.open("x") as out:
        json.dump(model,out,ensure_ascii=False,separators=(",",":"))
