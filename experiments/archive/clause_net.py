#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Bidirectional recurrent model for MIDI pitch and length across a text clause."""

import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
import json
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, WORD, chunks, phone
from inference.frontend.lexical_features import GROUPS

HIDDEN = 16
FEATURES = len(GROUPS)+17
SCALE = np.array([.20, 180.], dtype=np.float32)


def features(words, mark, labels, ranges, lengths, targets):
    rows = []
    for i, (word, (a,b,name), (w,hz)) in enumerate(zip(words,ranges,targets,strict=True)):
        if word != name or name != w:
            raise ValueError("Mismatched clause tokens")
        sounds = labels[a:b+1]
        vowels = [j for j in range(a,b+1) if labels[j][0] in VOWELS]
        rows.append([*(word in group for group in GROUPS),
                     len(word)/8, len(sounds)/6, len(vowels)/3, sum(lengths[a:b+1])/(.4*RATE),
                     sum(lengths[j] for j in vowels)/(.2*RATE), np.log2(hz/214)*5,
                     sounds[0][0] in VOWELS, sounds[-1][0] in VOWELS,
                     word in words[:i], word in words[i+1:], i==0, i==len(words)-1,
                     (i+.5)/len(words), min(len(words),24)/24,
                     mark==",", mark in ("!","?"), mark in (";",":")])
    return np.asarray(rows,dtype=np.float32)


def observations(batch):
    from training.corpus.alignment_io import load_pcm, read_tier
    from experiments.archive.expressive_midi import sampled_pitch
    from experiments.archive.speech import Voice, read_voice
    from inference.frontend.lexicon import read_lexicon

    corpus, directory, clips = batch
    bank = read_voice(directory)
    if bank["phrase_model"].get("clause_net"):
        raise ValueError("Expected a baseline bank")
    voice = Voice(bank,read_lexicon(directory/"pronunciation.dict"))
    known = voice.lexicon.keys() | bank["observed_pronunciations"].keys()
    cache, output = {}, []

    def record(words,mark,labels,ranges,lengths,targets):
        clauses.append(features(words,mark,labels,ranges,lengths,targets))
        for (a,b,w),(_,hz) in zip(ranges,targets,strict=True):
            plan.append((w,sum(lengths[a:b+1]),hz))

    for clip in clips:
        if any(w not in known for w in WORD.findall(chunks(clip["text"]))):
            continue
        clauses, plan = [], []
        voice.plan(clip["text"],observe_clause=record)
        path = corpus/"textgrids"/(clip["id"]+".TextGrid")
        words = [(a,b,w) for a,b,w in read_tier(path,"words") if WORD.fullmatch(w)]
        centres = np.array([(a+b)/2 for a,b,p in read_tier(path,"phones")
                            if b-a>=.035 and phone(p) and phone(p)[0] in VOWELS])
        signal = load_pcm(corpus/"decoded",clip["track"],cache)
        hz = sampled_pitch(signal,np.rint((centres+clip["offset_seconds"])*RATE).astype(int))
        matcher = SequenceMatcher(None,[w for w,_,_ in plan],[w for _,_,w in words],autojunk=False)
        y = np.full((len(plan),2),np.nan,dtype=np.float32)
        for i,j,n in matcher.get_matching_blocks():
            for k in range(n):
                _,frames,base = plan[i+k]
                a,b,_ = words[j+k]
                ratio = (b-a)*RATE/frames
                if not .35 < ratio < 2.8:
                    continue
                y[i+k,0] = np.log(ratio)
                voiced = hz[(centres>=a)&(centres<b)&(hz>=125)&(hz<=335)]
                if len(voiced):
                    y[i+k,1] = 1200*np.log2(np.median(voiced)/base)
        start = 0
        for x in clauses:
            output.append((clip["track"],x,y[start:start+len(x)]))
            start += len(x)
    return output


def collect(corpus,directory,output,jobs):
    from experiments.archive.phone_envelope import RESERVED

    clips = json.loads((corpus/"clips.json").read_bytes())
    if not clips or any(c["role"]!="inventory" or c["track"] in RESERVED for c in clips):
        raise ValueError("Expected inventory chapters only")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        batches = [(corpus,directory,clips[i::jobs]) for i in range(jobs)]
        rows = [item for group in pool.map(observations,batches) for item in group]
    tracks,x,y = zip(*rows)
    print(len(rows),"clauses",sum(map(len,x)),"words")
    with output.open("xb") as stream:
        np.savez(stream,tracks=tracks,sizes=list(map(len,x)),x=np.vstack(x),y=np.vstack(y))


SHAPES = [(FEATURES,HIDDEN),(HIDDEN,HIDDEN),(HIDDEN,)]*2+[(HIDDEN*2,2),(2,)]


def unpack(layers):
    params = []
    for expected,(shape,scale,data) in zip(SHAPES,layers,strict=True):
        if tuple(shape)!=expected or not np.isfinite(scale) or scale<=0:
            raise ValueError("Invalid recurrent layer")
        weights = np.frombuffer(base64.b64decode(data,validate=True),dtype="i1")
        params.append(weights.reshape(shape).astype(np.float32)*scale)
    return params


def forward(x,mask,params):
    """Scan a time-major batch, resetting state at padded boundaries."""
    states = []
    for i,step in ((0,1),(3,-1)):
        w,r,b = params[i:i+3]
        inputs = x@w+b
        state = np.zeros(inputs.shape[1:],dtype=x.dtype)
        history = np.empty_like(inputs)
        for t in range(len(x))[::step]:
            state = np.tanh(inputs[t]+state@r)*mask[t,:,None]
            history[t] = state
        states.append(history)
    h = np.concatenate(states,axis=2)
    return h@params[6]+params[7],h


def gradients(x,mask,params,h,dy):
    result = []
    for i,step,state,dh in zip((0,3),(1,-1),np.split(h,2,axis=2),
                               np.split(dy@params[6].T,2,axis=2),strict=True):
        r = params[i+1]
        carry = np.zeros_like(state[0])
        local = np.empty_like(state)
        for t in range(len(x))[::-step]:
            local[t] = (dh[t]+carry)*(1-state[t]**2)*mask[t,:,None]
            carry = local[t]@r.T
        prev = np.roll(state,step,axis=0)
        prev[0 if step==1 else -1] = 0
        g = local.reshape(-1,HIDDEN)
        result.extend((x.reshape(-1,FEATURES).T@g,prev.reshape(-1,HIDDEN).T@g,g.sum(0)))
    result.extend((h.reshape(-1,2*HIDDEN).T@dy.reshape(-1,2),dy.sum(axis=(0,1))))
    return result


def batches(data,select):
    sizes = data["sizes"]
    starts = np.cumsum(sizes)-sizes
    selected = np.flatnonzero(select)
    order = selected[np.argsort(sizes[selected])]
    for offset in range(0,len(order),192):
        rows = order[offset:offset+192]
        t = np.arange(sizes[rows].max())[:,None]
        mask = t<sizes[rows]
        indices = np.where(mask,starts[rows]+t,0)
        yield data["x"][indices], mask, np.where(mask[:,:,None],data["y"][indices],np.nan)


def train(groups,epochs):
    rng = np.random.default_rng(351)
    params = [rng.normal(0.,np.sqrt(1/sum(shape)),shape).astype(np.float32)
              if len(shape)==2 else np.zeros(shape,np.float32) for shape in SHAPES]
    first,second = [[np.zeros_like(p) for p in params] for _ in range(2)]
    step = 0
    for epoch in range(1,epochs+1):
        for j in rng.permutation(len(groups)):
            x,mask,target = groups[j]
            estimate,h = forward(x,mask,params)
            dy = np.clip(np.nan_to_num(estimate-target/SCALE),-.65,.65)/mask.sum(dtype=np.float32)
            step += 1
            rate = .003*np.sqrt(1-.999**step)/(1-.9**step)
            for p,g,m,v in zip(params,gradients(x,mask,params,h,dy),first,second,strict=True):
                m[:] = .9*m+.1*g
                v[:] = .999*v+.001*g*g
                p -= rate*m/(np.sqrt(v)+1e-8)
        yield epoch,params


def estimate(x,mask,params):
    return np.clip(forward(x,mask,params)[0]*SCALE,[-.22,-180.],[.22,180.])


def fit(path,output,epochs,book=None):
    from experiments.archive.phone_envelope import RESERVED
    from experiments.archive.phrase_net import pack

    with np.load(path) as archive:
        data = dict(archive)
    tracks = data["tracks"]
    use = np.ones(len(tracks),bool) if book is None else tracks//100==book
    test = use & (tracks%5==0)
    if set(tracks)&RESERVED or not (use & ~test).any() or not test.any() or epochs<1:
        raise ValueError("Need distinct inventory chapters")
    validation = list(batches(data,test))
    def error(params):
        delta = [y-(estimate(x,m,params) if params else 0) for x,m,y in validation]
        return np.nanmean(abs(np.vstack([d.reshape(-1,2) for d in delta])),axis=0,dtype=float)
    baseline = error(None)
    print("base", baseline, flush=True)
    best = (1.,0)
    for epoch,params in train(list(batches(data,use & ~test)),epochs):
        current = error(unpack(pack(params)))
        score = (current/baseline).mean()
        if score<best[0]:
            best = score,epoch
            print(epoch,current,flush=True)
    if not best[1]:
        raise ValueError("No improvement on inventory validation")
    for epoch,params in train(list(batches(data,use)),best[1]):
        pass
    model = dict(layers=pack(params),epochs=epoch,duration=1.,pitch=1.)
    with output.open("x") as stream:
        json.dump(dict(clause_net=model),stream,separators=(",",":"))


def preserve_range(hz, changes):
    """Keep the predicted register and avoid shrinking a clause's pitch range."""
    if len(hz) < 2:
        return np.zeros_like(changes)
    base = 1200*np.log2(hz)
    base -= base.mean()
    proposed = base+changes-changes.mean()
    scale = min(1.5, max(1., np.linalg.norm(base)/max(1.,np.linalg.norm(proposed))))
    delta = proposed*scale-base
    return delta*min(1.,180/max(1.,np.max(abs(delta))))


def adjust(params,model,words,mark,labels,ranges,lengths,targets):
    if not all(0 <= model[k] <= 1 for k in ("duration","pitch")):
        raise ValueError("Expected recurrent correction strengths in [0, 1]")
    x = features(words,mark,labels,ranges,lengths,targets)
    delta = estimate(x[:,None],np.ones((len(x),1),bool),params)[:,0]
    if model.get("preserve_range"):
        delta[:,1] = preserve_range(np.asarray([hz for _,hz in targets]),delta[:,1])
    durations = list(lengths)
    adjusted = []
    for (start,end,_),(word,hz),(duration,cents) in zip(ranges,targets,delta,strict=True):
        scale = np.exp(duration*model["duration"])
        for i in range(start,end+1):
            durations[i] = max(1,round(lengths[i]*scale))
        adjusted.append((word,float(hz*2**(cents*model["pitch"]/1200))))
    return durations,adjusted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode",required=True)
    gather = commands.add_parser("collect")
    for name in ("corpus","bank","output"):
        gather.add_argument(name,type=Path)
    trainer = commands.add_parser("fit")
    trainer.add_argument("matrix",type=Path)
    trainer.add_argument("output",type=Path)
    trainer.add_argument("--book",type=int,choices=range(4))
    trainer.add_argument("--epochs",type=int,default=24)
    args = parser.parse_args()
    if args.mode == "collect":
        collect(args.corpus,args.bank,args.output,4)
    else:
        fit(args.matrix,args.output,args.epochs,args.book)
