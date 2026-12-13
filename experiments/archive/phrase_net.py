#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Learn joint duration and register corrections from five-word windows."""

import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
import json
import math
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, WORD, chunks, phone
from inference.frontend.lexical_stress import load
from experiments.archive.phrase_pitch import CENTER_HZ


def context(words, mark, phones, spans, targets, table, stress):
    """Features are available before sample selection, within one clause."""
    if not words:
        raise ValueError("Expected at least one word")
    vectors = []
    for i, (word, labels, frames, target) in enumerate(zip(words,phones,spans,targets,strict=True)):
        count = len(words)
        entry = table.get(word,{}).get("any")
        vowels = [p for p in labels if p[0] in VOWELS]
        primary = stress.get((word,len(vowels)))
        vectors.append([
            1., math.log1p(entry[2])/8 if entry else 0., len(word)/8, len(labels)/6,
            len(vowels)/3, frames/RATE/.4, math.log2(target/CENTER_HZ)*5,
            primary is not None, (primary or 0)/3, labels[0][0] in VOWELS,
            labels[-1][0] in VOWELS, word in ("a","an","the","some","my","his","her","our","their"),
            word in ("to","of","in","by","at","for","on","from","with","into","as"),
            word in ("and","but","or","if","when","though","while","than","yet"),
            word in ("who","which","that","what","where","how","why","whose"),
            word in ("i","you","he","she","it","they","we","me","him","us","them"),
            word in ("is","was","were","had","be","have","has","would","could","should","may"),
            word.endswith(("ed","ing","ly")), i==0, i==count-1,
        ])
    padded = np.pad(np.asarray(vectors,dtype=np.float32),((2,2),(0,0)))
    extra = [[i/count, min(count,20)/20, min(i,6)/6, min(count-i-1,6)/6,
              mark==",", mark==".", mark in ("?","!"), mark in (";",":")]
             for i in range(count)]
    return np.column_stack([*(padded[j:j+count] for j in range(5)),extra]).astype(np.float32)


def training_rows(batch):
    from training.corpus.alignment_io import load_pcm, read_tier
    from experiments.archive.expressive_midi import sampled_pitch
    from experiments.archive.speech import Voice, read_voice
    from inference.frontend.lexicon import read_lexicon

    root,source,rows = batch
    bank = read_voice(source)
    if bank["phrase_model"].get("phrase_net"):
        raise ValueError("Expected uncorrected source bank")
    voice = Voice(bank,read_lexicon(source/"pronunciation.dict"))
    stress = load(source/"stress.dict")
    known = voice.lexicon.keys() | bank["observed_pronunciations"].keys()
    cache = {}
    result = []

    def record(words,i,labels,mark,durations):
        clause.append((labels,sum(durations)))
        if i+1 != len(words):
            return
        phones,spans = zip(*clause)
        hz = [next(predictions)[1] for w in words]
        vectors = context(words,mark,phones,spans,hz,bank["prosody"]["words"],stress)
        planned.extend(zip(words,vectors,spans,hz,strict=True))
        clause.clear()

    for row in rows:
        if any(w not in known for w in WORD.findall(chunks(row["text"]))):
            continue
        planned,clause = [],[]
        predictions = voice.expression.targets(row["text"])
        voice.plan(row["text"],observe_pace=record)
        path = root/"textgrids"/(row["id"]+".TextGrid")
        words = [(a,b,w) for a,b,w in read_tier(path,"words") if WORD.fullmatch(w)]
        centres = np.array([(a+b)/2 for a,b,p in read_tier(path,"phones")
                            if b-a>=.035 and phone(p) and phone(p)[0] in VOWELS])
        samples = load_pcm(root/"decoded",row["track"],cache)
        hz = sampled_pitch(samples,np.rint((centres+row["offset_seconds"])*RATE).astype(int))
        match = SequenceMatcher(None,[x[0] for x in planned],[w for _,_,w in words],autojunk=False)
        for i,j,n in match.get_matching_blocks():
            for k in range(n):
                _,x,span,base = planned[i+k]
                a,b,_ = words[j+k]
                ratio = (b-a)*RATE/span
                if not .35<ratio<2.8:
                    continue
                voiced = hz[(centres>=a)&(centres<b)&(hz>=125)&(hz<=335)]
                pitch = 1200*math.log2(float(np.median(voiced))/base) if len(voiced) else np.nan
                result.append((row["track"],x,math.log(ratio),pitch))
    return result


def gather(root,source,jobs):
    from experiments.archive.phone_envelope import RESERVED
    rows = json.loads((root/"clips.json").read_bytes())
    if jobs < 1:
        raise ValueError("Expected positive job count")
    if not rows or any(row["track"] in RESERVED or row["role"]!="inventory" for row in rows):
        raise ValueError("Expected inventory chapters only")
    width = math.ceil(len(rows)/jobs)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        batches = [(root,source,rows[i:i+width]) for i in range(0,len(rows),width)]
        tracks,x,d,p = zip(*(item for group in pool.map(training_rows,batches) for item in group))
    return np.array(tracks),np.stack(x),np.column_stack((d,p)).astype(np.float32)


SCALE = np.array([.24,160.],dtype=np.float32)


def train(x,y,epochs):
    """Mini-batch Adam with a masked Huber loss for missing voicing."""
    rng = np.random.default_rng(351)
    params = []
    for a,b in ((x.shape[1],40),(40,16),(16,2)):
        params.extend([rng.normal(0.,(2/(a+b))**.5,(a,b)).astype(np.float32),np.zeros(b,np.float32)])
    first = [np.zeros_like(w) for w in params]
    second = [np.zeros_like(w) for w in params]
    valid = np.isfinite(y)
    targets = np.where(valid,y/SCALE,0.)
    step = 0
    for epoch in range(1,epochs+1):
        order = rng.permutation(len(x))
        for start in range(0,len(x),512):
            indices = order[start:start+512]
            batch = x[indices]
            a,b,c,d,e,f = params
            h = np.tanh(batch@a+b)
            z = np.tanh(h@c+d)
            error = (z@e+f)-targets[indices]
            dy = np.clip(error,-.75,.75)*valid[indices]/len(batch)
            dz = (dy@e.T)*(1-z*z)
            dh = (dz@c.T)*(1-h*h)
            gradients = (batch.T@dh,dh.sum(0),h.T@dz,dz.sum(0),z.T@dy,dy.sum(0))
            step += 1
            rate = .003*math.sqrt(1-.999**step)/(1-.9**step)
            for w,g,m,v in zip(params,gradients,first,second,strict=True):
                m[:] = .9*m+.1*g
                v[:] = .999*v+.001*g*g
                w -= rate*m/(np.sqrt(v)+1e-8)
        yield epoch,params


def pack(params):
    layers = []
    for w in params:
        scale = max(1e-9,float(np.max(np.abs(w)))/127)
        encoded = base64.b64encode(np.rint(w/scale).astype("i1").tobytes()).decode("ascii")
        layers.append([list(w.shape),scale,encoded])
    return layers


def unpack(layers):
    shapes = [(108,40),(40,),(40,16),(16,),(16,2),(2,)]
    params = []
    for expected,(shape,scale,data) in zip(shapes,layers,strict=True):
        if expected != tuple(shape) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid phrase model weights")
        raw = np.frombuffer(base64.b64decode(data,validate=True),dtype="i1")
        params.append(raw.reshape(shape).astype(np.float32)*scale)
    return params


def predict(params,x):
    a,b,c,d,e,f = params
    h = np.tanh(x@a+b)
    y = np.tanh(h@c+d)@e+f
    return np.clip(y*SCALE,[-.25,-150.],[.25,150.])


def fit(tracks,x,y,epochs):
    from experiments.archive.phone_envelope import RESERVED

    if not len(x) or set(tracks)&RESERVED or epochs<1:
        raise ValueError("Expected nonempty inventory and positive epoch count")
    test = tracks%5==0
    if not test.any() or test.all():
        raise ValueError("Need disjoint sets of chapters")
    baseline = np.nanmean(abs(y[test]),axis=0)
    print("validation",int(test.sum()),"baseline",baseline,flush=True)
    best = (np.inf,0)
    for epoch,params in train(x[~test],y[~test],epochs):
        estimate = predict(unpack(pack(params)),x[test])
        error = np.nanmean(abs(y[test]-estimate),axis=0)
        score = np.mean(error/baseline)
        if score<best[0]:
            best = (score,epoch)
            print(epoch,error,flush=True)
    if not best[1]:
        raise ValueError("Invalid validation score")
    for _,params in train(x,y,best[1]):
        pass
    return dict(layers=pack(params),tracks=np.unique(tracks).tolist(),epochs=best[1],
                duration=1.,pitch=1.)


def adjust(model,params,words,mark,labels,ranges,durations,targets,table,stress):
    if not all(0<=model[k]<=1 for k in ("duration","pitch")):
        raise ValueError("Expected correction strengths from zero to one")
    if [word for word,_ in targets]!=words:
        raise ValueError("Predicted words differ from the pronunciation plan")
    phones = [labels[a:b+1] for a,b,_ in ranges]
    spans = [sum(durations[a:b+1]) for a,b,_ in ranges]
    hz = [value for _,value in targets]
    changes = predict(params,context(words,mark,phones,spans,hz,table,stress))
    result = list(durations)
    pitches = []
    for (start,end,word),value,(delta,cents) in zip(ranges,hz,changes,strict=True):
        scale = math.exp(float(delta)*model["duration"])
        for i in range(start,end+1):
            result[i] = max(1,round(result[i]*scale))
        pitches.append((word,value*2**(float(cents)*model["pitch"]/1200)))
    return result,pitches


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode",required=True)
    collect = commands.add_parser("collect")
    collect.add_argument("corpus",type=Path)
    collect.add_argument("source",type=Path)
    collect.add_argument("matrix",type=Path)
    collect.add_argument("--jobs",type=int,default=2)
    trainer = commands.add_parser("fit")
    trainer.add_argument("matrix",type=Path)
    trainer.add_argument("output",type=Path)
    trainer.add_argument("--epochs",type=int,default=20)
    args = parser.parse_args()
    if args.mode == "fit":
        with np.load(args.matrix,allow_pickle=False) as data:
            model = fit(data["tracks"],data["x"],data["y"],args.epochs)
        with args.output.open("x") as stream:
            json.dump(model,stream,separators=(",",":"))
        print(model["epochs"],"epochs",args.output.stat().st_size,"bytes")
    else:
        tracks,x,y = gather(args.corpus,args.source,args.jobs)
        with args.matrix.open("xb") as stream:
            np.savez_compressed(stream,tracks=tracks,x=x,y=y)
        print(x.shape,np.isfinite(y).sum(axis=0))
