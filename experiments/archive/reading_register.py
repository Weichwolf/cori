#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Estimate a shared pitch offset for the current clause from inventory text."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from experiments.archive.phrase_register import observations


def features(words,mark):
    n = len(words)
    if not n:
        raise ValueError("Expected a nonempty clause")
    return {"@bias":1., "@short":float(n<=3),"@long":float(n>=10),
            "@comma":float(mark==","),"@question":float(mark=="?"),
            "@exclamation":float(mark=="!"),
            **{w:1/np.sqrt(n) for w in sorted(set(words))}}


def predict(model,words,mark):
    weights = model["weights"]
    return float(np.clip(sum(weights.get(k,0)*v for k,v in features(words,mark).items()),-120,120))


def adjust(model,words,mark,targets):
    if [w for w,_ in targets]!=list(words):
        raise ValueError("Pitch targets and clause differ")
    cents = predict(model,words,mark)
    if "taper" in model:
        from experiments.archive.phrase_pitch import CENTER_HZ
        lo,hi = model["taper"]
        if not lo<hi:
            raise ValueError("Expected increasing register limits")
        def weight(hz):
            base = 1200*np.log2(hz/CENTER_HZ)
            return min(1.,max(0.,(hi-base)/(hi-lo)))
        return [(word,float(hz*2**(cents*weight(hz)/1200))) for word,hz in targets]
    factor = 2**(cents/1200)
    return [(word,hz*factor) for word,hz in targets]


def fit(rows,size):
    counts = Counter(w for _,words,_,_ in rows for w in set(words))
    keys = sorted([k for k in features(["a"],".") if k.startswith("@")])
    keys.extend(sorted(counts,key=lambda w:(-counts[w],w))[:size])
    columns = {k:i for i,k in enumerate(keys)}
    x = np.zeros((len(rows),len(keys)))
    y,mass = [],[]
    for i,(_,words,mark,values) in enumerate(rows):
        for k,v in features(words,mark).items():
            if k in columns:
                x[i,columns[k]] = v
        y.append(np.median(values))
        mass.append(min(8,len(values)))
    y = np.array(y)
    prior = np.diag([0 if k=="@bias" else 100 if k.startswith("@") else 18 for k in keys])
    residual = y
    for _ in range(5):
        w = np.asarray(mass)*np.minimum(1,130/np.maximum(1,abs(residual)))
        beta = np.linalg.solve((x.T*w)@x+prior,x.T@(w*y))
        residual = y-x@beta
    return dict(tracks=sorted({t for t,_,_,_ in rows}),
                weights={k:int(round(v)) for k,v in zip(keys,beta,strict=True) if round(v)})


def train(corpus,bank,matrix,size):
    if size < -1:
        raise ValueError("Expected -1 for the constant or a nonnegative vocabulary size")
    rows = []
    for track,_,words,mark,y in observations(corpus,bank,matrix):
        keep = y[np.isfinite(y)]
        if len(keep):
            rows.append((track,words,mark,keep))
    if not rows:
        raise ValueError("Missing inventory pitch observations")
    errors = []
    for fold in range(5):
        train_rows = [r for r in rows if r[0]%5!=fold]
        model = fit(train_rows,max(0,size))
        centre = np.median(np.concatenate([r[3] for r in train_rows]))
        for track,words,mark,values in rows:
            if track%5==fold:
                delta = round(centre) if size==-1 else predict(model,words,mark)
                errors.extend((track,y,y-centre,y-delta,delta) for y in values)
    results = np.array(errors)
    for group in (results,results[results[:,4]<0],results[results[:,4]>=50]):
        if len(group):
            print(len(group),"words, MAE original / constant / fitted",abs(group[:,1:4]).mean(axis=0).round(2))
    if size==-1:
        with np.load(matrix) as data:
            tracks = np.repeat(data["tracks"],data["sizes"])
            base = data["x"][:,17].astype(float)*240
            residual = data["y"][:,1].astype(float)
        valid = (tracks<100)&np.isfinite(residual)
        for lo,hi in ((-150,50),(-100,200)):
            changes = []
            for fold in range(5):
                test = valid&(tracks%5==fold)
                centre = round(np.median(residual[valid&~test]))
                weight = np.clip((hi-base[test])/(hi-lo),0.,1.)
                changes.extend(abs(residual[test]-centre*weight))
            print("taper",lo,hi,"MAE",round(float(np.mean(changes)),2))
        centre = int(round(np.median(np.concatenate([r[3] for r in rows]))))
        return dict(tracks=sorted({r[0] for r in rows}),weights={"@bias":centre})
    return fit(rows,size)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus","bank","matrix","output"):
        cli.add_argument(k,type=Path)
    cli.add_argument("--size",type=int,default=0,help="Lexical terms, 0 for punctuation or -1 for constant")
    args = cli.parse_args()
    model = train(args.corpus,args.bank,args.matrix,args.size)
    with args.output.open("x") as stream:
        json.dump(model,stream,separators=(",",":"))
