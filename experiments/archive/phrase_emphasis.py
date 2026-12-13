#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Predict duration residuals from recurring clause patterns in inventory text."""

import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS
from inference.frontend.lexical_features import GROUPS


def kind(word):
    for i, group in enumerate(GROUPS):
        if word in group:
            return chr(65+i)
    return "*"


def patterns(words, index, labels, lengths):
    """Each feature is available within a single text clause."""
    padded = ["^", "^", *words, "$", "$"]
    a, b, word, c, d = padded[index:index+5]
    roles = "".join(kind(w) if w not in ("^", "$") else w for w in (a,b,word,c,d))
    centre = roles[2]
    syllables = str(min(3, sum(p[0] in VOWELS for p in labels)))
    boundary = str(min(2, len(words)-1-index))
    span = str(min(14, round(sum(lengths)/(.050*RATE))))
    pace = str(min(9, round(sum(lengths)/(.015*RATE*len(labels)))))
    yield "L"+roles[:3]
    yield "R"+roles[2:]
    yield "B"+roles[1:4]
    yield "S"+roles[1:4]+syllables
    yield "T"+roles[1:4]+span
    yield "V"+roles[3:]+syllables+centre
    yield "X"+roles[:2]+syllables+centre
    yield "C"+centre+syllables+boundary+span
    yield "P"+centre+syllables+boundary+pace
    yield "A"+roles[1]+word
    yield "Z"+roles[3]+word
    yield "N"+centre+c
    yield "D"+b+" "+word
    yield "F"+word+" "+c
    yield "I"+word+boundary
    yield "E"+word+span
    yield "H"+word+pace
    yield "Y"+centre+boundary+labels[-1]
    for j, (left,right) in enumerate(((a,c),(b,d),(word,a),(word,b),(word,c),(word,d))):
        if left == right:
            yield "="+str(j)+centre
    if word in words[:index]:
        yield "<"+centre
    if word in words[index+1:]:
        yield ">"+centre


def correction(model, words, index, labels, lengths):
    ms = sum(model.get(key, 0) for key in patterns(words, index, labels, lengths))
    if "extension_gain" in model:
        gain = model["extension_gain"]
        if not 0 <= gain <= 3:
            raise ValueError("Expected extension gain in [0, 3]")
        ms = round(max(0, ms)*gain)
    return max(-45, min(90, ms))


def adjust(model, words, labels, ranges, lengths):
    result = list(lengths)
    for index, (a,b,word) in enumerate(ranges):
        if words[index] != word:
            raise ValueError("Emphasis words disagree with pronunciation")
        part = lengths[a:b+1]
        ms = correction(model, words, index, labels[a:b+1], part)
        if ms:
            scale = max(.75, min(1.35, 1+ms*.001*RATE/sum(part)))
            result[a:b+1] = [max(1, round(t*scale)) for t in part]
    return result


def matrix(rows):
    import numpy as np
    from scipy.sparse import csr_matrix
    from experiments.archive.phone_envelope import RESERVED

    if not rows or any(r[0] in RESERVED for r in rows):
        raise ValueError("Expected inventory chapters only")
    keys = [tuple(patterns(w,i,p,t)) for _,w,i,p,_,t,_,_ in rows]
    counts = Counter(k for group in keys for k in group)
    vocab = {k:i for i,k in enumerate(sorted(k for k,v in counts.items() if v>=40))}
    cols, offsets = [], [0]
    for group in keys:
        cols.extend(vocab[k] for k in group if k in vocab)
        offsets.append(len(cols))
    x = csr_matrix((np.ones(len(cols)), cols, offsets), shape=(len(rows),len(vocab)))
    y = np.array([ref-sum(t)*1000/RATE for _,_,_,_,_,t,ref,_ in rows])
    return list(vocab), x, y, np.array([r[0] for r in rows])


def fit(x, y, steps=320):
    """Greedy robust regression over a sparse binary design."""
    import numpy as np

    xt = x.T.tocsr()
    counts = np.diff(xt.indptr)
    weights = np.zeros(x.shape[1], dtype=int)
    if not np.any(counts >= 40):
        return weights
    residual = y.copy()
    for _ in range(steps):
        sums = xt @ np.clip(residual, -90, 90)
        score = np.where(counts>=40, abs(sums)/np.sqrt(counts+75), 0)
        j = score.argmax()
        delta = int(round(.55*sums[j]/(counts[j]+45)))
        if not delta:
            break
        weights[j] += delta
        residual[xt.indices[xt.indptr[j]:xt.indptr[j+1]]] -= delta
    return weights


def train(rows):
    import numpy as np

    vocab,x,y,tracks = matrix(rows)
    out = np.zeros_like(y)
    for fold in range(4):
        test = tracks%4 == fold
        out[test] = x[test] @ fit(x[~test], y[~test])
    # Apply the same absolute and relative limits as the MIDI compiler.
    for i, (_, _, _, _, _, lengths, _, _) in enumerate(rows):
        span = sum(lengths)*1000/RATE
        out[i] = min(90, .35*span, max(-45, -.25*span, out[i]))
    for subset in (np.ones(len(y), dtype=bool), out>=15, out<=-15):
        if subset.any():
            print(int(subset.sum()), "words, absolute ms before/after",
                  [round(float(abs(v[subset]).mean()), 3) for v in (y,y-out)],
                  "mean residual/prediction", [round(float(v[subset].mean()), 2) for v in (y,out)])
    model = {k:int(w) for k,w in zip(vocab, fit(x,y), strict=True) if w}
    print(len(model), "terms", sorted(model.items(),key=lambda p:-abs(p[1]))[:15])
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = train(json.loads(args.rows.read_bytes()))
    with args.output.open("x") as stream:
        json.dump({"phrase_emphasis":model}, stream, ensure_ascii=False, separators=(",",":"))
