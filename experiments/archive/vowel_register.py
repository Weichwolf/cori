#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Estimate vowel centre F0 from text and planned word register."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from training.corpus.corpus_split import EXCLUDED
from experiments.archive.vowel_direction import features, observe


def predictors(words,phones,lengths,hz,stress):
    rows = features(words,phones,lengths,hz,stress)
    for i,(k,x) in enumerate(rows):
        before = phones[k-1][0]
        after = phones[k+1][0]
        r = x[1]
        age = min(i,5)/5
        left = min(len(rows)-i-1,5)/5
        extras = [age,left,i==1,i==2,i==len(rows)-2,
                  max(0,r),r*age,r*left,r*x[14],r*x[6],r*x[7],
                  *[p in group for p in (before,after)
                    for group in ("ptkcfsʃθh","bdɡvzʒð","mnŋ","lɹwj")],
                  *[phones[k][0] in g for g in ("ɪiʊʉ","aeɛɑɒɔ","əɜʌ")]]
        yield k,[*x,*extras]


def signature(corpus,source):
    """Invalidate cached text features when planner inputs or the split change."""
    digest = sha256(b"vowel-register-window-power-v1")
    for path in [corpus/"clips.json",*(source/name for name in (
            'bank.json',"phrase-model.json","prosody.json","pronunciation.dict",
            "stress.dict","english.udpipe"))]:
        if path.exists():
            digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def collect(corpus,source,output,jobs):
    from experiments.archive.book_cases import audit_bank
    from experiments.archive.speech import read_voice
    audit_bank(source,read_voice(source),EXCLUDED)
    clips = json.loads((corpus/"clips.json").read_bytes())
    if not clips or any(c["track"] in EXCLUDED or c["role"]!="inventory" for c in clips):
        raise ValueError("Expected only inventory chapters")
    batches = [(corpus,source,clips[i::jobs]) for i in range(jobs)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = [row for batch in pool.map(partial(observe,register_features=predictors),batches) for row in batch]
    tracks,x,y = zip(*rows)
    with output.open("xb") as f:
        np.savez(f,tracks=tracks,x=x,y=y,signature=signature(corpus,source))
    print(len(rows),"voiced inventory vowels")


def playback(source,folder):
    """Measure what the fixed voice delivers at the aligned vowel centres."""
    from scipy.io import wavfile
    from experiments.archive.bank import RATE
    from inference.frontend.text import VOWELS, phone
    from training.corpus.alignment_io import read_tier
    from experiments.archive.fit_pcm import inventory
    from experiments.archive.measure_pitch_transfer import inventory_positions
    from experiments.archive.pitch_feedback import contour
    from experiments.archive.speech import Voice, read_voice
    from inference.frontend.lexicon import read_lexicon

    voice = Voice(read_voice(source),read_lexicon(source/"pronunciation.dict"))
    rows = []
    def record(words,mark,phones,ranges,lengths,targets):
        for k,x in predictors(ranges,phones,lengths,[h for _,h in targets],voice.expression.stress):
            plan.append((phones[k],x))

    for clip in inventory(folder):
        plan = []
        voice.plan(clip["text"],observe_clause=record)
        stem = clip["id"]+"--inventory"
        grid = folder/"clean/grids"/(stem+".TextGrid")
        vowels = [(a,b,p) for a,b,label in read_tier(grid,"phones")
                  if (p:=phone(label)) and p[0] in VOWELS]
        rate,pcm = wavfile.read(folder/"clips"/(stem+".wav"))
        if rate!=RATE:
            raise ValueError("Expected 44.1 kHz playback")
        if not vowels:
            continue
        centres = np.array([round(RATE*(a+b)/2) for a,b,_ in vowels])
        pitch = contour(pcm,centres)[0]
        mapping = inventory_positions([p for p,_ in plan],[p for _,_,p in vowels])
        for i,j in mapping.items():
            a,b,_ = vowels[j]
            if b-a>=.035 and abs(pitch[j])<800:
                rows.append((clip["track"],plan[i][1],pitch[j]))
    if not rows:
        raise ValueError("Missing voiced playback vowels")
    return tuple(map(np.asarray,zip(*rows)))


def fit(x,y,ridge):
    """Robust linear calibration in cents, shrunk towards 65% of word F0."""
    prior = .65*200*x[:,1]
    weight = np.ones(len(y))
    for _ in range(6):
        xt = x.T*weight
        delta = np.linalg.solve(xt@x+ridge*np.eye(x.shape[1]),xt@(y-prior))
        weight = 100/np.maximum(100,np.abs(prior+x@delta-y))
    delta[1] += .65*200
    return delta


def estimate(rows,ridge):
    tracks,x,y = rows
    if not len(tracks) or set(tracks)&EXCLUDED or not np.isfinite(y).all():
        raise ValueError("Expected finite inventory pitch labels")
    test = tracks%5==0
    if test.all() or not test.any():
        raise ValueError("Need both train and validation chapters")
    val = x[test]@fit(x[~test],y[~test],ridge)
    print(len(y),test.sum(),"validation MAE word / attenuated / fitted",
          np.mean(abs(y[test,None]-np.column_stack((200*x[test,1],130*x[test,1],val))),axis=0).round(2))
    return fit(x,y,ridge)


def train(source,folder,matrix,output,reading=False):
    with np.load(matrix) as data:
        natural = tuple(data[k] for k in ("tracks","x","y"))
    if set(natural[0])&EXCLUDED:
        raise ValueError("Reserved natural pitch labels")
    if reading:
        natural = tuple(v[natural[0]<100] for v in natural)
    target = estimate(natural,120.)
    rendered = playback(source,folder)
    actual = estimate(rendered,50.)
    coefficients = np.rint((target-actual)*4).astype(int)
    x = rendered[1]
    for name,mask in (("all",x[:,0]>0),("initial",x[:,6]>0),("final",x[:,7]>0),
                      ("stressed",x[:,14]>0),("high",x[:,1]>.75),("low",x[:,1]<-.75)):
        if mask.any():
            print(name,mask.sum(),"word / predicted original / predicted replay / correction",
                  (x[mask].mean(0)@np.column_stack((np.eye(len(target))[1]*200,target,
                                                    actual,coefficients/4))).round(1))
    tracks = sorted(set(natural[0].tolist())|set(rendered[0].tolist()))
    with output.open("x") as f:
        json.dump(dict(weights=coefficients.tolist(),tracks=tracks),f,separators=(",",":"))


def adjust(model,words,phones,lengths,goal,stress):
    """Interpolate predicted corrections between vowel centres within a word."""
    gain = model.get("gain",1.)
    if not np.isfinite(gain) or not 0<=gain<=3:
        raise ValueError("Invalid vowel register gain")
    hz = [goal[a] for a,_,_ in words]
    rows = list(predictors(words,phones,lengths,hz,stress))
    contrast = model.get("contrast",gain)
    if not np.isfinite(contrast) or not 0<=contrast<=4:
        raise ValueError("Invalid stress contrast gain")
    if not rows or not (gain or contrast):
        return goal
    ids,x = zip(*rows)
    limit = model.get("limit",230)
    if not np.isfinite(limit) or not 0<limit<=450:
        raise ValueError("Invalid vowel register limit")
    delta = np.asarray(x)@np.asarray(model["weights"])*.25
    times = np.cumsum(lengths)-np.asarray(lengths)*.5
    result = list(goal)
    shift = dict(zip(ids,delta,strict=True))
    for a,b,_ in words:
        anchors = [k for k in range(a,b+1) if k in shift]
        if anchors:
            offsets = np.asarray([shift[k] for k in anchors])
            target = gain*offsets
            if contrast!=gain and len(anchors)>1:
                centre = np.average(offsets,weights=[lengths[k] for k in anchors])
                target = gain*centre+contrast*(offsets-centre)
            cents = np.interp(times[a:b+1],times[anchors],np.clip(target,-limit,limit))
            result[a:b+1] = (goal[a]*np.exp2(cents/1200)).tolist()
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","bank","calibration","matrix","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--jobs",type=int,default=4)
    cli.add_argument("--reading",action="store_true",help="Fit the Frankenstein register only")
    args = cli.parse_args()
    if not args.matrix.exists():
        collect(args.corpus,args.bank,args.matrix,args.jobs)
    else:
        from experiments.archive.book_cases import audit_bank
        from experiments.archive.speech import read_voice
        audit_bank(args.bank,read_voice(args.bank),EXCLUDED)
        with np.load(args.matrix) as data:
            if "signature" not in data or str(data["signature"])!=signature(args.corpus,args.bank):
                cli.error("Incompatible cached features. Use a fresh matrix path.")
    train(args.bank,args.calibration,args.matrix,args.output,args.reading)
