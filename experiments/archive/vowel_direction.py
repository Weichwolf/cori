#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Learn signed pitch movement across vowels from predicted clause context."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
import json
import math
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, WORD, chunks, phone
from experiments.archive.phone_envelope import family, RESERVED
from inference.frontend.lexical_features import GROUPS
from experiments.archive.pitch_feedback import contour

FRACTIONS = (.23,.5,.77)


def features(words,phones,lengths,hz,stress):
    """Use only the text planner's phone durations, stresses and word registers."""
    rows = []
    registers = [1200*math.log2(h/214) for h in hz]
    for i,(a,b,word) in enumerate(words):
        vowels = [k for k in range(a,b+1) if phones[k][0] in VOWELS]
        primary = stress.get((word,len(vowels))) if stress else None
        reg = registers[i]
        up = (reg-registers[max(i-1,0)])/200
        down = (registers[min(i+1,len(words)-1)]-reg)/200
        for rank,k in enumerate(vowels):
            span = min(2.4,lengths[k]/(.1*RATE))
            first,last = rank==0,rank+1==len(vowels)
            onset,final = i==0 and first,i==len(words)-1 and last
            left,right = family(phones[k-1]),family(phones[k+1])
            x = [1.,reg/200,up,down,first*up,last*down,onset,final,
                 i==0,i==len(words)-1,i==len(words)-2,first,last,
                 len(vowels)==1,primary==rank,primary is None,
                 (i+.5)/len(words), min(len(words),15)/15,
                 *[word in g for g in GROUPS],
                 *[label==group for label in (left,right) for group in ("V","N","F","C")],
                 phones[k] in ("ə","ɪ"),"ː" in phones[k]]
            rows.append((k,[*x,*(v*span for v in x),span**2]))
    return rows


def observe(batch,*,register_features=None):
    from experiments.archive.speech import Voice, read_voice
    from inference.frontend.lexicon import read_lexicon
    from training.corpus.alignment_io import read_tier, load_pcm
    corpus,directory,clips = batch
    bank = read_voice(directory)
    voice = Voice(bank,read_lexicon(directory/"pronunciation.dict"))
    known = voice.lexicon.keys() | bank["observed_pronunciations"].keys()
    cache,rows = {},[]

    def record(words,mark,labels,ranges,lengths,targets):
        extract = register_features or features
        for k,x in extract(ranges,labels,lengths,[hz for _,hz in targets],voice.expression.stress):
            plan.append((labels[k],x))

    for clip in clips:
        if any(w not in known for w in WORD.findall(chunks(clip["text"]))):
            continue
        plan = []
        voice.plan(clip["text"],observe_clause=record)
        grid = corpus/"textgrids"/(clip["id"]+".TextGrid")
        vowels = [(a,b,p) for a,b,label in read_tier(grid,"phones")
                  if (p:=phone(label)) and p[0] in VOWELS]
        if not vowels:
            continue
        pcm = load_pcm(corpus/"decoded",clip["track"],cache)
        fractions = (.5,) if register_features else FRACTIONS
        times = np.array([round(RATE*(clip["offset_seconds"]+a+(b-a)*f))
                          for a,b,_ in vowels for f in fractions])
        pitches = contour(pcm,times)[0].reshape(-1,len(fractions))
        matcher = SequenceMatcher(None,[v[0] for v in plan],[v[2] for v in vowels],autojunk=False)
        for i,j,n in matcher.get_matching_blocks():
            for offset in range(n):
                a,b,_ = vowels[j+offset]
                p = pitches[j+offset]
                if register_features:
                    if b-a>=.035 and abs(p[0])<800:
                        rows.append((clip["track"],plan[i+offset][1],p[0]))
                elif b-a>=.045 and np.all(np.abs(np.diff(p))<350):
                    rows.append((clip["track"],plan[i+offset][1],p[2]-p[0],p[1]-(p[0]+p[2])/2))
    return rows


def collect(corpus,bank,output,jobs):
    clips = json.loads((corpus/"clips.json").read_bytes())
    if not clips or any(c["track"] in RESERVED or c["role"]!="inventory" for c in clips):
        raise ValueError("Inventory chapters required")
    batches = [(corpus,bank,clips[i::jobs]) for i in range(jobs)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = [row for batch in pool.map(observe,batches) for row in batch]
    track,x,slope,curve = zip(*rows)
    with output.open("xb") as f:
        np.savez(f,track=track,x=x,y=np.column_stack((slope,curve)))
    print(len(rows),"aligned inventory vowels")


def fit(x,y,rise_weight=1.):
    """Robustly estimate signed step and midpoint deviation in cents."""
    if not 1<=rise_weight<=8:
        raise ValueError("Expected rise weight between 1 and 8")
    prior = 1+(rise_weight-1)*np.clip(y[:,0]/80,0,1)
    weights = prior
    for _ in range(5):
        xt = x.T*weights
        coefficients = np.linalg.solve(xt@x+45*np.eye(x.shape[1]),xt@y)
        error = np.abs(y-x@coefficients)
        weights = prior*np.minimum(1.,70/np.maximum(1.,error[:,0]+error[:,1]))
    return np.rint(coefficients*4).astype(int).tolist()


def estimate(x,model):
    values = x@np.asarray(model["weights"])/4
    if "rising" in model:
        # Restore rare rises only when the second fit predicts an actual rise.
        rise = x@np.asarray(model["rising"])/4
        weight = np.clip(rise/35,0,1)
        values[:,0] += weight*(rise-values[:,0])
    return values


def coefficients(x,y,rise_weight):
    model = dict(weights=fit(x,y))
    if rise_weight!=1:
        model["rising"] = [row[0] for row in fit(x,y,rise_weight)]
    return model


def train(source,output,rise_weight=1.):
    with np.load(source) as data:
        x,y,tracks = (data[k] for k in ("x","y","track"))
    if set(tracks)&RESERVED:
        raise ValueError("Reserved recording in training data")
    test = tracks%5==0
    if not test.any() or test.all():
        raise ValueError("Expected both training and validation chapters")
    score = estimate(x[test],coefficients(x[~test],y[~test],rise_weight))
    print("Inventory validation",test.sum(),"median step and curvature errors",
          np.median(abs(y[test]-score),axis=0).round(1),
          "correlation",np.corrcoef(y[test,0],score[:,0])[0,1].round(3))
    model = coefficients(x,y,rise_weight)
    model["tracks"] = sorted(set(tracks.tolist()))
    with output.open("x") as f:
        json.dump(model,f,separators=(",",":"))


def predict(model,words,phones,lengths,hz,stress):
    points = features(words,phones,lengths,hz,stress)
    if not points:
        return {}
    x = np.array([row for _,row in points])
    values = estimate(x,model)
    return {k:tuple(v) for (k,_),v in zip(points,values,strict=True)}


def steer(events,pitch,hop):
    """Correct signed glide errors with a bounded, zero-centred pitch ramp."""
    from scipy.ndimage import gaussian_filter1d

    output = np.zeros_like(pitch,dtype=float)
    for event in events:
        for a,b,target in event.get("direction_targets",()):
            first = round((event["at"]+a)/hop)
            last = round((event["at"]+b)/hop)
            if first<1 or last>=len(pitch)-1 or last-first<5:
                continue
            local = pitch[first-1:last+2]
            if not np.all(np.abs(np.diff(local))<120):
                continue
            observed = local[-3:].mean()-local[:3].mean()
            half = max(-95.,min(95.,.5*(target-observed)))
            margin = min(first,len(pitch)-1-last,round(.018*RATE/hop))
            times = np.arange(first-margin,last+margin+1)
            output[times] += np.interp(times,[times[0],first,last,times[-1]],[0,-half,half,0])
    return gaussian_filter1d(output,.006*RATE/hop)


def adjust(shape,motion,blend):
    """Convert a 23–77% pitch interval to the player's 15–85% knots."""
    if not 0<=blend<=1:
        raise ValueError("Expected blend between zero and one")
    scale = .70/.54
    half = np.clip(motion[0]*scale/2,-155,155)
    arch = np.clip(motion[1]*scale,-55,55)
    a,b,c = shape
    return [float(a+blend*(b-half-arch-a)),b,float(c+blend*(b+half-arch-c))]


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit",type=Path)
    parser.add_argument("--reuse",action="store_true",help="Read the existing observation archive")
    parser.add_argument("--rise-weight",type=float,default=1.)
    for name in ("corpus","bank","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--jobs",type=int,default=4)
    args = parser.parse_args()
    if not args.reuse:
        collect(args.corpus,args.bank,args.output,args.jobs)
    elif not args.fit:
        parser.error("--reuse requires --fit")
    if args.fit:
        train(args.output,args.fit,args.rise_weight)
