#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Learn bounded lexical pause adjustments with one word of lookahead."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from inference.models.reading_pause import features, predict, terms
from training.fit.reading_pause import fit, observations


def learn(rows, quantile=.5):
    if not 0 < quantile < 1:
        raise ValueError("Invalid quantile")
    counts = Counter(t for _,_,words,after,_,_ in rows for t in terms(words,after))
    keys = [k for k,n in counts.most_common(76) if n>=12]
    design = []
    for _,_,words,after,_,_ in rows:
        active = terms(words,after)
        design.append(features(",",words,after)+[k in active for k in keys])
    x = np.asarray(design)
    y = np.asarray([row[-1] for row in rows])
    penalty = np.full(x.shape[1],18.)
    penalty[0] = .001
    residual = y-np.median(y)
    for _ in range(16):
        weight = np.where(residual>0,quantile,1-quantile)*120/np.maximum(60,abs(residual))
        beta = np.linalg.solve((x.T*weight)@x+np.diag(penalty),x.T@(weight*y))
        residual = y-x@beta
    values = np.rint(beta).astype(int).tolist()
    size = len(features(",",["a"],"b"))
    return dict(weights={",":values[:size]},comma_terms=dict(zip(keys,values[size:],strict=True)))


def compare(rows):
    errors = []
    for fold in range(5):
        train = [r for r in rows if r[0]%5!=fold]
        models = [fit([r for r in train if r[0]<100]),learn(train),learn(train,.4)]
        for track,mark,words,after,_,gap in rows:
            if track%5==fold and track<100:
                errors.append([predict(m,mark,words,after,0)-gap for m in models])
    error = np.asarray(errors)
    print(len(error),"Frankenstein commas, legacy / median / lower")
    print("MAE",abs(error).mean(0),"bias",error.mean(0),
          "long", (error>150).sum(0),"short",(error < -150).sum(0))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus","source","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--quantile",type=float,default=.5)
    args = parser.parse_args()
    model = json.loads((args.source/"phrase-model.json").read_bytes())
    data = [r for r in observations(args.corpus,model,all_books=True) if r[1]=="," and not r[4]]
    compare(data)
    print(len(data),"training commas")
    adjustment = learn(data,args.quantile)
    gaps = model["reading_pause"]
    gaps["weights"][","] = adjustment["weights"][","]
    gaps["comma_terms"] = adjustment["comma_terms"]
    gaps["tracks"] = sorted(set(gaps["tracks"])|{r[0] for r in data})
    with args.output.open("x") as out:
        json.dump(model,out,ensure_ascii=False,separators=(",",":"))
