#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Predict comma gaps from a clause and one word of streaming lookahead."""

from collections import Counter
from difflib import SequenceMatcher
import json

import numpy as np

from inference.frontend.text import WORD


def features(words, after):
    n = min(len(words), 10)
    length = min(sum(map(len, words))//5, 12)
    last = words[-1]
    first = words[0]
    return (f"r{after}",f"d{after}_{min(n,4)}",f"g{after[:2]}",f"y{min(len(after),6)}",
            "bias", f"n{n}", f"l{length}", f"s{min(9,len(last))}",
            f"f{first}", f"e{last}", f"x{last[-2:]}", f"p{last[-3:]}",
            f"a{first}_{min(n,4)}", f"b{last}_{min(n,4)}",
            f"m{min(5,n)}_{min(6,len(last))}")


def examples(text, aligned, model):
    from inference.frontend.lexicon import phrase_parts
    parts = phrase_parts(text, model.get("linked_commas", ()), model.get("trailing_commas", ()))
    tokens = []
    boundaries = {}
    for i, part in enumerate(parts):
        words = WORD.findall(part)
        tokens.extend(words)
        if words and i+1 < len(parts) and parts[i+1] == ",":
            boundaries[len(tokens)-1] = words
    match = SequenceMatcher(None, [w for _, _, w in aligned], tokens, autojunk=False)
    for i, j, size in match.get_matching_blocks():
        for k in range(size-1):
            if j+k in boundaries:
                gap = round(1000*(aligned[i+k+1][0]-aligned[i+k][1]))
                if 0 <= gap <= 1500:
                    yield boundaries[j+k], tokens[j+k+1], gap


def observations(corpus, model):
    from training.corpus.alignment_io import read_tier
    from experiments.archive.phone_envelope import RESERVED

    clips = json.loads((corpus/"clips.json").read_bytes())
    if not clips or any(c["role"] != "inventory" or c["track"] in RESERVED for c in clips):
        raise ValueError("Expected inventory chapters only")
    if set(model["comma_tracks"]) != {c["track"] for c in clips}:
        raise ValueError("Comma models must use the same training chapters")
    for clip in clips:
        path = corpus/"textgrids"/(clip["id"]+".TextGrid")
        aligned = [(a,b,w) for a,b,w in read_tier(path, "words") if WORD.fullmatch(w)]
        for words, after, gap in examples(clip["text"], aligned, model):
            yield clip["track"], words, after, gap


def fit(rows):
    from scipy.sparse import csr_matrix, diags
    from scipy.sparse.linalg import spsolve

    terms = [features(words, after) for _, words, after, _ in rows]
    counts = Counter(t for group in terms for t in group)
    names = {t:i for i,(t,n) in enumerate(counts.most_common(205)) if n >= 18}
    if not names:
        raise ValueError("Insufficient training data")
    i,j = zip(*((k,names[t]) for k,group in enumerate(terms) for t in group if t in names))
    x = csr_matrix((np.ones(len(i)),(i,j)),shape=(len(rows),len(names)))
    y = np.array([gap for _,_,_,gap in rows])
    residual = y-np.median(y)
    # Iteratively reweight toward the conditional median. Bound the weights
    # because alignment times are quantized to 10 ms.
    for _ in range(10):
        weights = 1/np.maximum(1,abs(residual)/50)
        beta = spsolve(x.T@diags(weights)@x + diags(np.full(len(names), 4.)), x.T@(weights*y))
        residual = y-x@beta
    return {t:round(float(beta[i])) for t,i in names.items() if abs(beta[i]) >= 1}


def predict(model, words, after):
    return max(40,min(650,sum(model.get(t,0) for t in features(words, after))))


def validate(rows):
    # Split by chapter. Estimate both predictors from the same training rows.
    errors = []
    for fold in range(5):
        train = [r for r in rows if r[0]%5 != fold]
        fit_model = fit(train)
        medians = {k:np.median([gap for _,words,_,gap in train if min(10,len(words)) == k])
                   for k in range(1,11)}
        for track, words, after, gap in rows:
            if track%5 == fold:
                baseline = medians[min(10,len(words))]
                estimate = predict(fit_model, words, after)
                errors.append((abs(baseline-gap), abs(estimate-gap)))
    return np.stack([np.mean(errors,axis=0),np.median(errors,axis=0),np.percentile(errors,90,axis=0)])


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = json.loads((args.bank/"phrase-model.json").read_bytes())
    rows = list(observations(args.corpus, model))
    print(len(rows), "observations, mean/median/p90 absolute gap errors (ms)")
    print(validate(rows))
    model["comma_duration"] = fit(rows)
    with args.output.open("x") as stream:
        json.dump(model, stream, ensure_ascii=False, separators=(",",":"))
