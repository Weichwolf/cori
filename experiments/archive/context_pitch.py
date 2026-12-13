#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Predict vowel edge pitch relative to the centre from local phonetic context."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from experiments.archive.context_energy import features, observations
from inference.frontend.lexical_stress import load
from experiments.archive.phone_envelope import family


def terms_for(word,index,count,rank,size,primary,left,vowel,right,width):
    base = features(word,index,count,rank,size,primary,left,vowel,right,width)
    edge = "e" if index+1==count else "b" if not index else "m"
    role = "s" if size==1 else "f" if not rank else "l" if rank+1==size else "i"
    position = edge+role
    duration = min(8,round(width*40))
    return (*base,position,f"{position}{duration}",position+vowel,
            f"on{edge}{left}",f"off{edge}{right}",f"ctx{family(left)}{family(right)}",
            f"attack{family(left)}{duration}",f"release{family(right)}{duration}")


def fit(rows):
    from scipy.sparse import csr_matrix,diags,eye
    from scipy.sparse.linalg import spsolve

    counts = Counter(t for _,terms,_ in rows for t in terms)
    keys = {k:i for i,(k,n) in enumerate(counts.most_common(650)) if n>=50}
    if not keys:
        raise ValueError("Insufficient voiced examples")
    indices = [[keys[t] for t in terms if t in keys] for _,terms,_ in rows]
    offsets = np.cumsum([0,*map(len,indices)])
    x = csr_matrix((np.ones(offsets[-1]),np.concatenate(indices),offsets),
                   shape=(len(rows),len(keys)))
    y = np.array([target for _,_,target in rows])
    weights = np.ones(len(rows))
    for _ in range(4):
        xt = x.T@diags(weights)
        params = spsolve((xt@x+35*eye(len(keys))).tocsc(),xt@y)
        weights = 45/np.maximum(45,np.mean(abs(y-x@params),axis=1))
    return {k:np.rint(params[i]).astype(int).tolist() for k,i in keys.items()
            if max(abs(params[i]))>=1.5}


def contour(model,terms,baseline):
    if not baseline:
        return baseline
    left = right = 0
    for term in terms:
        if term in model:
            a,b = model[term]
            left += a
            right += b
    centre = baseline[1]
    return [centre+max(-180,min(180,left)),centre,centre+max(-180,min(180,right))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    model = json.loads((args.bank/"phrase-model.json").read_bytes())
    rows = list(observations(args.corpus,model,load(args.bank/"stress.dict"),pitch_features=terms_for))
    if sorted({track for track,_,_ in rows})!=model["breath"]["tracks"]:
        raise ValueError("Context and baseline training chapters differ")
    result = fit(rows)
    with args.output.open("x") as stream:
        json.dump(result,stream,ensure_ascii=False,separators=(",",":"))
    print(len(rows),"vowels",len(result),"features",args.output.stat().st_size,"bytes")
