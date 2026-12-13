#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Estimate phrase-edge pitch loss from paired inventory performances."""

import argparse
import json
from pathlib import Path

import numpy as np

from inference.frontend.text import WORD
from experiments.archive.phone_envelope import RESERVED
from inference.frontend.lexicon import phrase_parts


def features(size,i,mark):
    # The first and last words of a short phrase can influence one another.
    start = np.exp(-max(0,i-1)/1.3)
    end = np.exp(-(size-1-i)/1.3)
    length = np.clip((size-6)/8,-.5,1.)
    return np.array([1.,start,end,end*int(any(c in mark for c in ".!?")),
                     start*length,end*length])


def examples(folder,model):
    from experiments.evaluation.compare_book import audio, compare_words, words

    rows = json.loads((folder/"inventory.json").read_bytes())
    if not rows or any(r["role"]!="inventory" or r["track"] in RESERVED or r["track"]>=100
                       for r in rows):
        raise ValueError("Expected Frankenstein inventory recordings only")
    for row in rows:
        case = row["id"]
        parts = phrase_parts(row["text"],model.get("linked_commas",()),model.get("trailing_commas",()))
        plan = []
        for j,part in enumerate(parts):
            tokens = WORD.findall(part)
            mark = parts[j+1] if j+1<len(parts) else "."
            plan.extend((w,features(len(tokens),i,mark)) for i,w in enumerate(tokens))
        names = [case+"--"+suffix for suffix in ("original","inventory")]
        ref,gen = [words(folder/"grids"/(n+".TextGrid")) for n in names]
        if [w for _,_,w in ref]!=[w for w,_ in plan]:
            continue
        x,y = [audio(folder/"clips"/(n+".wav")) for n in names]
        pairs,_,_ = compare_words(x,y,ref,gen,case,"inventory")
        for pair in pairs:
            a,b = pair["original_pitch_hz"],pair["generated_pitch_hz"]
            if a and b and pair["voiced_comparison_frames"]>=3:
                w,vector = plan[pair["index"]]
                if w!=pair["word"]:
                    raise ValueError("Pitch alignment differs from text")
                yield row["track"],vector,1200*np.log2(a/b)


def fit(rows):
    tracks,x,y = map(np.asarray,zip(*rows,strict=True))
    beta = np.zeros(x.shape[1])
    for _ in range(10):
        weights = 140/np.maximum(140,abs(y-x@beta))
        normal = (x.T*weights)@x+np.diag([1.,8.,8.,15.,12.,12.])
        beta = np.linalg.solve(normal,x.T@(weights*y))
    return dict(tracks=sorted(set(tracks.tolist())),weights=beta.round(2).tolist())


def contrast(targets,ranges,lengths,gain):
    """Expand predicted phrase movement while preserving the timed log mean."""
    if not 0<=gain<=1:
        raise ValueError("Expected contrast gain in [0,1]")
    if len(targets)<4:
        return targets
    hz = np.array([f for _,f in targets])
    if not np.all(hz>0):
        raise ValueError("Expected positive word register targets")
    cents = 1200*np.log2(hz)
    movement = np.mean(cents[:2])-np.mean(cents[-2:])
    # Hold the first two words together, then glide to the closing pair.
    t = np.clip((np.arange(len(targets))-1)/(len(targets)-3),0,1)
    shape = .5*np.cos(np.pi*t)
    duration = [sum(lengths[a:b+1]) for a,b,_ in ranges]
    change = np.clip(gain*movement,-150,150)*(shape-np.average(shape,weights=duration))
    return [(word,float(f)) for (word,_),f in zip(targets,hz*2**(change/1200),strict=True)]


def adjust(model,targets,mark):
    result = []
    for i,(word,hz) in enumerate(targets):
        cents = features(len(targets),i,mark)@model["weights"]
        result.append((word,hz*2**(np.clip(cents,-120,120)/1200)))
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("calibration","source","output"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    model = json.loads((args.source/"phrase-model.json").read_bytes())
    samples = list(examples(args.calibration,model))
    model["cadence"] = fit(samples)
    print(len(samples),model["cadence"])
    with args.output.open("x") as stream:
        json.dump(model,stream,separators=(",",":"),ensure_ascii=False)
