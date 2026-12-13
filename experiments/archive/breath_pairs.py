#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Model a second breath in long clauses with a joint spacing penalty."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from experiments.archive.breath_choice import matrix
from experiments.archive.breath_group import seconds
from experiments.archive.phrase_break import observations


def arrangements(words,parse):
    base = matrix(words,parse)
    n = len(base)
    elapsed = np.cumsum([0]+[seconds(w) for w in words])
    left = np.r_[0,elapsed[2:-2]]
    right = elapsed[-1]-left
    single = np.column_stack((base,np.zeros((n,4))))
    indices = np.column_stack((np.arange(n),np.zeros(n,dtype=int)))
    i,j = np.triu_indices(n,2)
    i,j = i[i>0],j[i>0]
    span = left[j]-left[i]
    pair = single[i]+single[j]
    pair[:,-4:] = np.column_stack((np.ones(len(i)),np.minimum(span,4),
                                    np.maximum(0,2-span),np.minimum(np.minimum(left[i],right[j]),span)))
    return np.vstack((single,pair)),np.vstack((indices,np.column_stack((i,j))))


def target(gaps,indices):
    durations = np.array([0,*gaps[1:-1]])
    score = np.where(durations>=120,durations,0)
    return int(score[indices].sum(axis=1).argmax())


def learn(rows):
    x = np.vstack([a for _,a,_,_ in rows])
    starts = np.cumsum([0]+[len(a) for _,a,_,_ in rows])
    groups = np.repeat(np.arange(len(rows)),np.diff(starts))
    selected = starts[:-1]+[target(g,k) for _,_,k,g in rows]
    penalty = np.full(x.shape[1],3.)
    penalty[[0,-4]] = .01

    def objective(w):
        scores = x@w
        scores -= np.maximum.reduceat(scores,starts[:-1])[groups]
        weights = np.exp(scores)
        sums = np.add.reduceat(weights,starts[:-1])
        losses = np.log(sums)-scores[selected]
        residual = weights/sums[groups]
        residual[selected] -= 1
        return losses.sum()+.5*(w*penalty)@w,x.T@residual+penalty*w

    result = minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",
                      options={"maxiter":600,"ftol":1e-10})
    if not result.success:
        raise ValueError(result.message)
    return np.rint(result.x*100).astype(int).tolist()


def marginal(values,indices,weights):
    p = softmax(values@np.asarray(weights)/100)
    return np.bincount(indices.ravel(),weights=np.repeat(p,2))[1:]


def evaluate(name,gaps,scores,counts):
    ranked = gaps[np.argsort(-scores)]>=120
    precision = ranked.cumsum()/np.arange(1,len(ranked)+1)
    print(name,len(gaps),int(ranked.sum()),np.mean(precision[ranked]),
          [int(ranked[:k].sum()) for k in counts],flush=True)


def development(folder,grammar,baseline,model):
    """Score ranked text predictions against development word alignments."""
    import csv
    from experiments.archive.clause_syntax import parser
    from inference.frontend.lexicon import phrase_parts
    from experiments.archive.speech import WORD

    parse = parser(grammar)
    if baseline["tracks"]!=model["tracks"]:
        raise ValueError("Expected matching training tracks")
    with (folder/"result/words.csv").open() as stream:
        reference = {(row["case"],int(row["index"])):(row["word"],float(row["reference_gap_ms"] or 0))
                     for row in csv.DictReader(stream)}
    rows = []
    for lab in sorted((folder/"synth/cori").glob("*.lab")):
        case = lab.stem.split("--")[0]
        start = 0
        for part in phrase_parts(lab.read_text()):
            words = WORD.findall(part)
            if len(words)>=4:
                x,k = arrangements(words,parse)
                old = softmax(x[:len(words)-2,:-4]@baseline["choice"]/100)[1:]
                new = marginal(x,k,model["weights"])
                for i,(a,b) in enumerate(zip(old,new,strict=True),2):
                    label,gap = reference[case,start+i]
                    if label!=words[i]:
                        raise ValueError("Word alignment mismatch")
                    rows.append((gap,a,b))
            start += len(words)
    gaps,old,new = np.array(rows).T
    for name,scores in (("one",old),("two",new)):
        evaluate(name,gaps,scores,(3,5,10,20))


def train(corpus,cache):
    from experiments.archive.breath_choice import fit
    clauses = []
    for _ in observations(corpus,clauses=clauses,extract=lambda *_:None):
        pass
    def parse(words):
        return tuple(map(tuple,cache[" ".join(words)]))
    rows = [(t,*arrangements(w,parse),g) for t,w,g in clauses]
    results = []
    for fold in range(5):
        data = [row for row in rows if row[0]%5!=fold]
        baseline = fit([(t,x[:len(g)-1,:-4],g) for t,x,_,g in data])
        model = learn(data)
        for track,x,k,g in rows:
            if track%5==fold:
                p = softmax(x[:len(g)-1,:-4]@baseline/100)[1:]
                results.extend(zip(g[1:-1],p,marginal(x,k,model),strict=True))
    gaps,old,new = np.array(results).T
    for name,scores in (("one",old),("two",new)):
        evaluate(name,gaps,scores,(25,50,100,200,500))
    return dict(tracks=sorted({t for t,_,_,_ in rows}),weights=learn(rows))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("corpus","cache","output"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--development",type=Path,nargs=3,metavar=("RUN","GRAMMAR","BASELINE"))
    args = parser.parse_args()
    result = train(args.corpus,json.loads(args.cache.read_bytes()))
    with args.output.open("x") as stream:
        json.dump(result,stream,separators=(",",":"))
    if args.development:
        folder,grammar,baseline = args.development
        development(folder,grammar,json.loads(baseline.read_bytes()),result)
