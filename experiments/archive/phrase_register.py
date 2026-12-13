#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit relative register changes at clause boundaries from inventory word targets."""

import argparse
import json
from pathlib import Path

import numpy as np

from inference.frontend.text import WORD, chunks
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.phrase_pitch import CENTER_HZ
from experiments.archive.speech import Voice, read_voice
from inference.frontend.lexicon import phrase_parts, read_lexicon


def observations(corpus, bank_path, matrix):
    """Recover clause text in the order of clause_net.collect's four batches."""
    clips = json.loads((corpus/"clips.json").read_bytes())
    if not clips or any(c["role"]!="inventory" or c["track"] in RESERVED for c in clips):
        raise ValueError("Expected only inventory chapters")
    bank = read_voice(bank_path)
    model = bank["phrase_model"]
    voice = Voice(bank,read_lexicon(bank_path/"pronunciation.dict"))
    known = voice.lexicon.keys() | bank["observed_pronunciations"].keys()
    with np.load(matrix) as data:
        tracks,sizes,x,y = (data[k] for k in ("tracks","sizes","x","y"))
    index = start = 0
    for batch in range(4):
        for clip in clips[batch::4]:
            if any(w not in known for w in WORD.findall(chunks(clip["text"]))):
                continue
            parts = [p for p in phrase_parts(clip["text"],model["linked_commas"],
                                              model["trailing_commas"]) if p]
            for j,part in enumerate(parts):
                words = WORD.findall(part)
                if not words:
                    continue
                stop = start+len(words)
                if (tracks[index]!=clip["track"] or sizes[index]!=len(words)
                        or any(len(w)!=8*x[start+i,12] for i,w in enumerate(words))):
                    raise ValueError("Clause matrix and inventory disagree")
                before = parts[j-1].strip() if j else "."
                mark = parts[j+1].strip() if j+1<len(parts) else "."
                if clip["track"]<100:
                    yield clip["track"],before,words,mark,y[start:stop,1]
                index += 1
                start = stop
    if index!=len(tracks) or start!=len(y):
        raise ValueError("Incomplete clause matrix coverage")


def features(before,words,mark):
    """Use one punctuation mark of history and no future speech."""
    def symbol(s):
        return s if s in (",",";","!",":","?") else "."
    left,right = symbol(before),symbol(mark)
    n = len(words)
    address = words[:2]==["my","dear"] or words[0]=="dear"
    attribution = any(w in ("said","cried","replied","asked","answered","exclaimed")
                      for w in words[:3])
    question = words[0] in ("how","what","when","why","who","where","which")
    for i in range(n):
        yield [1,left==".",left==",",left==";",left==":",left=="!",left=="?",
               right==".",right==",",right==";",right=="!",right=="?",
               left=="." and right==",", left=="," and right==",",
               n<=3,n>=10,n<=3 and right==",",address,attribution,question,
               words[0]=="and",words[0]=="but",words[0]=="i",words[0]=="my",
               words[0]=="he" or words[0]=="she",words[0]=="you"]


def design(rows):
    tracks, features_by_word, errors = [], [], []
    for track,before,words,mark,values in rows:
        for i,(f,y) in enumerate(zip(features(before,words,mark),values,strict=True)):
            if np.isfinite(y):
                tracks.append(track)
                features_by_word.append(f+[v*(i<2) for v in f]+[v*(i>=len(words)-2) for v in f])
                errors.append(y)
    t,x,y = np.array(tracks),np.array(features_by_word,float),np.array(errors,float)
    # The narrator's average register varies between recording sessions.
    for track in set(t):
        y[t==track] -= np.median(y[t==track])
    return t,x,y


def fit(x,y):
    residual = y
    for _ in range(6):
        w = 120/np.maximum(120,abs(residual))
        beta = np.linalg.solve((x.T*w)@x+np.eye(x.shape[1])*55,x.T@(w*y))
        residual = y-x@beta
    return np.rint(beta).astype(int)


def pitch_projection(base,delta):
    """Return the linear drift introduced by register conditioning."""
    if len(base)<2 or np.ptp(base)==0:
        raise ValueError("Expected a range of inventory pitch targets")
    return np.polyfit(base,delta,1)


def adjust(model,before,words,mark,targets):
    weights = np.asarray(model["weights"]).reshape(3,-1)
    output = []
    for i,(f,(word,hz)) in enumerate(zip(features(before,words,mark),targets,strict=True)):
        if words[i]!=word:
            raise ValueError("Word target does not match clause")
        base,first,last = weights@f
        cents = base+first*(i<2)+last*(i>=len(words)-2)
        if projection := model.get("projection"):
            slope,offset = projection
            cents -= slope*1200*np.log2(hz/CENTER_HZ)+offset
        if abs(cents)<model.get("minimum_cents",0):
            cents = 0
        output.append((word,float(hz*2**(max(-150,min(150,cents))/1200))))
    return output


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus","bank","matrix","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--preserve",action="store_true")
    args = parser.parse_args()
    t,x,y = design(observations(args.corpus,args.bank,args.matrix))
    if args.preserve:
        with np.load(args.matrix) as data:
            ids = np.repeat(data["tracks"],data["sizes"])
            keep = (ids<100)&np.isfinite(data["y"][:,1])
            if not np.array_equal(t,ids[keep]):
                raise ValueError("Misaligned pitch features")
            # clause_net.features stores five times the log2 frequency ratio.
            base = data["x"][keep,17].astype(float)*(1200/5)
    predicted = np.zeros(len(y))
    for fold in range(5):
        test = t%5==fold
        weights = fit(x[~test],y[~test])
        predicted[test] = x[test]@weights
        if args.preserve:
            slope,shift = pitch_projection(base[~test],x[~test]@weights)
            predicted[test] -= slope*base[test]+shift
    for mask in (np.ones(len(y),bool),abs(predicted)>=50):
        print(mask.sum(),np.mean(abs(y[mask])),np.mean(abs(y[mask]-predicted[mask])))
    model = dict(tracks=np.unique(t).tolist(),weights=fit(x,y).tolist())
    if args.preserve:
        model["projection"] = pitch_projection(base,x@model["weights"]).round(6).tolist()
    with args.output.open("x") as f:
        json.dump(model,f,separators=(",",":"))
