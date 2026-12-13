#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit coupled source pitches at vowel joins using inventory text plans."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve

from inference.frontend.text import VOWELS
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.hold_context import collect


def joins(rows,units):
    for row in rows:
        track = row["track"]
        if not 0<track<100 or track in EXCLUDED or not row["id"].startswith(f"{track:02}-"):
            raise ValueError("Expected Frankenstein inventory plans")
        notes = row["notes"]
        for (a,p),(b,q) in zip(notes,notes[1:]):
            if not p or not q or not p[-1] or not q[0]:
                continue
            left,right = units[a],units[b]
            phone = left["phones"][-1]
            if phone[0] not in VOWELS or phone!=right["phones"][0]:
                continue
            if not (145<left["pitch_end"]<305 and 145<right["pitch_start"]<305):
                continue
            if min(p[-1],q[0])<=0 or not np.isfinite([p[-1],q[0]]).all():
                raise ValueError("Invalid voiced register")
            yield (a,-1),(b,0),600*np.log2(p[-1]*q[0]/214**2)


def fit(edges,units,coupling):
    """Robust pitch regression with an adjacency penalty and fixed sustain loops."""
    if not edges or not np.isfinite(coupling) or coupling<0:
        raise ValueError("Expected vowel joins and finite nonnegative coupling")
    keys = sorted({k for a,b,_ in edges for k in (a,b)})
    index = {k:i for i,k in enumerate(keys)}
    prior = np.array([1200*np.log2(units[f]["pitch_start" if i==0 else "pitch_end"]/214)
                      for f,i in keys])
    free = np.array([not units[f].get("loop") for f,i in keys])
    a,b = np.array([(index[left],index[right]) for left,right,_ in edges]).T
    targets = .65*np.array([v for _,_,v in edges])
    if not np.isfinite(targets).all():
        raise ValueError("Expected finite pitch targets")
    count = len(edges)
    incidence = coo_matrix((np.repeat([1.,-1.],count),
                            (np.tile(np.arange(count),2),np.r_[a,b])),
                           shape=(count,len(keys))).tocsr()
    laplacian = (incidence.T@incidence)*coupling
    values = prior.copy()
    ids = np.r_[a,b]
    y = np.tile(targets,2)
    for _ in range(6):
        weight = 150/np.maximum(150,abs(values[ids]-y))
        h = diags(6+np.bincount(ids,weights=weight))+laplacian
        rhs = np.bincount(ids,weights=weight*y)+6*prior-h@prior
        values[free] = prior[free]+spsolve(h[free][:,free],rhs[free])
    return {k:float(214*np.exp2(v/1200)) for k,v in zip(keys,values,strict=True)}


def errors(edges,units,goals):
    def cents(key):
        file,i = key
        hz = goals.get(key,units[file]["pitch_start" if i==0 else "pitch_end"])
        return 1200*np.log2(hz/214)

    for left,right,goal in edges:
        a,b = cents(left),cents(right)
        yield (abs(a-.65*goal)+abs(b-.65*goal))/2,abs(a-b)


def validate(rows,units,coupling):
    """Estimate pitch and mismatch on held inventory chapters with fixed selections."""
    folds = [list(joins([r for r in rows if r["track"]%5==i],units)) for i in range(5)]
    results = []
    for i,test in enumerate(folds):
        train = [edge for j,fold in enumerate(folds) if j!=i for edge in fold]
        results.extend(errors(test,units,fit(train,units,coupling)))
    return np.mean(results,axis=0)


if __name__=="__main__":
    from experiments.archive.edge_clock import build
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","source","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--jobs",type=int,default=5)
    cli.add_argument("--coupling",type=float,default=1.)
    args = cli.parse_args()
    rows = collect(args.corpus,args.source,args.jobs,all_notes=True)
    units = json.loads((args.source/'bank.json').read_bytes())["units"]
    table = {u["file"]:u for u in units}
    edges = list(joins(rows,table))
    print(len(rows),"plans",len(edges),"vowel joins")
    goals = fit(edges,table,args.coupling)
    print("Pitch and join MAE in cents")
    print("Prior",np.mean(list(errors(edges,table,{})),axis=0).round(2))
    print("Fit",np.mean(list(errors(edges,table,goals)),axis=0).round(2))
    print("Five folds",validate(rows,table,args.coupling).round(2))
    build(args.source,args.output,1.,214,edge_targets=goals)
    packed = json.loads((args.output/'bank.json').read_bytes())["units"]
    print("Packed",np.mean(list(errors(edges,{u["file"]:u for u in packed},{})),axis=0).round(2))
