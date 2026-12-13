#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Rank an uninterrupted reading and possible internal breath positions together."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from experiments.archive.breath_group import design
from experiments.archive.phrase_break import observations


def matrix(words, parse):
    values, _ = design(words, parse)
    # Row zero is the uninterrupted reading. The first column of each
    # other row is an intercept shared by every possible pause location.
    return np.vstack((np.zeros(values.shape[1]),values))


def targets(gaps):
    # The compiler supports one internal break. Prefer the longest recorded
    # one, with at least two words on either side of the boundary.
    valid = np.array(gaps[1:-1])
    if not len(valid):
        raise ValueError("Expected at least four words")
    return int(valid.argmax())+1 if valid.max()>=120 else 0


def fit(rows):
    x = np.vstack([values for _,values,_ in rows])
    offsets = np.cumsum([0]+[len(values) for _,values,_ in rows])
    ids = np.repeat(np.arange(len(rows)),np.diff(offsets))
    selected = offsets[:-1]+np.array([targets(gaps) for _,_,gaps in rows])
    penalty = np.full(x.shape[1],4.)
    penalty[0] = .01

    def objective(w):
        score = x@w
        score -= np.maximum.reduceat(score,offsets[:-1])[ids]
        p = np.exp(score)
        totals = np.add.reduceat(p,offsets[:-1])
        loss = np.log(totals).sum()-score[selected].sum()
        residual = p/totals[ids]
        residual[selected] -= 1
        return loss+.5*(penalty*w)@w, x.T@residual+penalty*w

    result = minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",
                      options={"maxiter":400,"ftol":1e-10})
    if not result.success:
        raise ValueError(result.message)
    return np.rint(result.x*100).astype(int).tolist()


def choice(values,weights):
    p = softmax(values@np.asarray(weights)/100)
    best = int(p[1:].argmax())+1
    return best+1,float(p[best]),float(1-p[0])


def distribute(ranges,durations,probabilities,frames,focus):
    """Share the expected breath time, with a local peak before each break."""
    result = list(durations)
    spans = np.array([sum(durations[a:b+1]) for a,b,_ in ranges],dtype=float)
    weights = np.full(len(spans),sum(probabilities)*(1-focus),dtype=float)
    for i,p in enumerate(probabilities,2):
        local = np.exp(-abs(np.arange(len(spans))-(i-1))/1.25)
        weights += focus*p*local*spans.sum()/(local@spans)
    for (a,b,_),w in zip(ranges,weights,strict=True):
        ratio = 1+min(.16,frames*w/spans.sum())
        for k in range(a,b+1):
            result[k] = round(durations[k]*ratio)
    return result


def pace(words,ranges,durations,parse,model):
    from experiments.archive.bank import RATE
    if len(words)<4:
        return durations
    if "layers" in model:
        from experiments.archive.break_net import inputs, probabilities
        probability = probabilities(inputs(words,parse),model["layers"])
        return distribute(ranges,durations,probability,.35*RATE,model["focus"])
    p = softmax(matrix(words,parse)@np.asarray(model["choice"])/100)
    if 1-p[0]<model.get("threshold",0):
        return durations
    return distribute(ranges,durations,p[1:],.4*RATE,model["focus"])


def train(corpus,parse):
    clauses = []
    for _ in observations(corpus,clauses=clauses,extract=lambda *_:None):
        pass
    rows = [(track,matrix(words,parse),gaps) for track,words,gaps in clauses]
    predictions = []
    for fold in range(5):
        weights = fit([row for row in rows if row[0]%5!=fold])
        for track,x,gaps in rows:
            if track%5==fold:
                index,confidence,risk = choice(x,weights)
                predictions.append((confidence,risk,gaps[index-1],sum(g for g in gaps[1:-1] if g>=120)))
    for threshold in (.2,.3,.4,.5,.6):
        samples = [g for p,_,g,_ in predictions if p>=threshold]
        if samples:
            print(threshold,len(samples),sum(g>=120 for g in samples),np.median(samples))
    for low,high in zip((0,.1,.2,.4,.6),(.1,.2,.4,.6,1.01)):
        group = [(r,g,t) for _,r,g,t in predictions if low<=r<high]
        if group:
            risk,gap,total = np.array(group).T
            print(low,len(group),round(risk.mean(),3),int((total>0).sum()),
                  int((gap>=120).sum()),round(total.mean(),1))
    return dict(tracks=sorted({t for t,_,_ in rows}),choice=fit(rows),focus=.75)


if __name__=="__main__":
    from experiments.archive.clause_syntax import parser
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus","grammar","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--cache",type=Path)
    args = cli.parse_args()
    if args.cache:
        cache = json.loads(args.cache.read_bytes())
        def parse(words):
            return tuple(map(tuple,cache[" ".join(words)]))
    else:
        parse = parser(args.grammar)
    model = train(args.corpus,parse)
    with args.output.open("x") as stream:
        json.dump(model,stream,separators=(",",":"))
