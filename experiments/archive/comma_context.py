#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Predict a distribution over comma durations with bounded text context."""

import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from inference.frontend.text import WORD
from experiments.archive.clause_syntax import features as syntax, parser
from training.corpus.corpus_split import EXCLUDED
from inference.frontend.lexical_features import lexical, SYLLABLE
from inference.models.reading_pause import features as baseline
from inference.frontend.lexicon import phrase_parts

WIDTH = 5
EDGES = np.arange(25,801,50)


def features(left,right,parse,book=0,mark=None):
    """Parse the unpunctuated transition to measure how closely the sides bind."""
    if not left or not 1<=len(right)<=WIDTH:
        raise ValueError("Expected a clause and bounded right context")
    words = tuple(left[-12:])+tuple(right)
    i = len(words)-len(right)
    tree = parse(words)
    x = baseline(",",left,right[0])+syntax(tree,i)
    x += lexical(left[-2] if len(left)>1 else "")
    x += lexical(right[1] if len(right)>1 else "")
    x += [len(right)/WIDTH,len(right)==1,len(right)<=2,len(right)==WIDTH,
          sum(max(1,len(SYLLABLE.findall(w))) for w in right)/8,
          left[0]==right[0],left[-1]==right[0],left[-1][-1] in "tdkpg",
          left[-1][-1] in "szf",right[0][0] in "aeiou",len(left)==len(right)]
    for part in (tree[:i],tree[i:]):
        x.extend(any(t[0]==label for t in part) for label in
                 ("VERB","AUX","PRON","NOUN","ADJ","ADV","SCONJ","CCONJ","PROPN"))
    x.extend(book==k for k in (1,2,3))
    if mark is not None:
        # The following mark distinguishes short insertions from sentence ends.
        reporting = {"said","saying","asked","answered","replied","cried","called",
                     "whispered","added","exclaimed","shouted","continued","remarked"}
        x.extend([mark==",",mark in (".","!","?"),mark in ("!","?"),mark in (";",":"),
                  left[-1] in reporting,any(w in reporting for w in left[-3:]),
                  right[0] in reporting,any(w in reporting for w in right),
                  left[0] in ("if","when","while","after","before","as","though"),
                  right[0] in ("with","without","in","on","at","by","for"),
                  right[0] in ("i","he","she","it","they","we","you"),
                  right[0] in ("which","who","whose","where","that","whom")])
    return x


def preview_words(tail,width,complete):
    """Stop at punctuation or a line ending, never accept a partial last word."""
    from inference.frontend.lexicon import PUNCTUATION, TITLE_PERIOD
    tail = TITLE_PERIOD.sub(r"\1",tail)
    if width!=WIDTH:
        raise ValueError("Invalid context width")
    stop = PUNCTUATION.search(tail)
    tokens = list(WORD.finditer(tail[:stop.start()] if stop else tail))
    if not (complete or stop):
        if len(tokens)<width or tail[tokens[width-1].end():] in ("","'"):
            return None
    result = tuple(t.group() for t in tokens[:width])
    if result and stop and len(result)<width:
        return (*result,stop.group()[0])
    return result


def raw_contexts(text):
    parts = phrase_parts(text)
    result = {}
    pos = 0
    for i,part in enumerate(parts):
        pos += len(WORD.findall(part))
        if part=="," and i+1<len(parts):
            words = WORD.findall(parts[i+1])[:WIDTH]
            mark = parts[i+2][0] if i+2<len(parts) and len(words)<WIDTH else ""
            if words:
                result[pos] = (words,mark)
    return result


def contexts(text,model,preview=()):
    """Capture printed boundaries before inferred breaks alter the clauses."""
    parts = phrase_parts(text,model.get("linked_commas",()),model.get("trailing_commas",()))
    marked = model.get("comma_context",{}).get("marked")
    raw = raw_contexts(text) if marked else {}
    pos = 0
    result = {}
    for j,part in enumerate(parts):
        left = WORD.findall(part)
        pos += len(left)
        if left and j+1<len(parts) and parts[j+1]==",":
            if pos in raw:
                result[pos] = left,*raw[pos]
                continue
            mark = "" if marked else None
            right = WORD.findall(parts[j+2])[:WIDTH] if j+2<len(parts) else []
            if not right and j+3>=len(parts):
                right = list(preview[:WIDTH])
                if right and not WORD.fullmatch(right[-1]):
                    token = right.pop()
                    if marked:
                        mark = token
            if right:
                result[pos] = left,right,mark
    return result


def examples(text,aligned,model):
    parts = phrase_parts(text,model.get("linked_commas",()),model.get("trailing_commas",()))
    if [w for p in parts for w in WORD.findall(p)]!=[w for a,b,w in aligned]:
        return
    raw = raw_contexts(text)
    for pos,(left,right,_) in contexts(text,model).items():
        gap = round(1000*(aligned[pos][0]-aligned[pos-1][1]))
        if 0<=gap<=1500:
            yield left,right,gap,raw.get(pos,(right,""))


def extract(batch):
    from training.corpus.alignment_io import read_tier
    root,bank,clips = batch
    parse = parser(bank/"english.udpipe")
    model = json.loads((bank/"phrase-model.json").read_bytes())
    rows = []
    for row in clips:
        path = root/"textgrids"/(row["id"]+".TextGrid")
        aligned = [(a,b,w) for a,b,w in read_tier(path,"words") if WORD.fullmatch(w)]
        track = row["track"]
        for left,right,gap,(raw,mark) in examples(row["text"],aligned,model):
            rows.append((track,gap,features(left,right[:1],parse,track//100),
                         features(left,right,parse,track//100),features(left,raw,parse,track//100,mark)))
    return rows


def collect(root,bank,jobs):
    clips = json.loads((root/"clips.json").read_bytes())
    if not clips or any(c["role"]!="inventory" or c["track"] in EXCLUDED for c in clips):
        raise ValueError("Expected inventory chapters only")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = [r for batch in pool.map(extract,[(root,bank,clips[i::jobs]) for i in range(jobs)]) for r in batch]
    if not rows:
        raise ValueError("No comma examples")
    tracks,gaps,one,five,marked = zip(*rows)
    return np.array(tracks),np.array(gaps),np.array(one,np.float32),np.array(five,np.float32),np.array(marked,np.float32)


def distribution(layers,x):
    from scipy.special import softmax
    arrays = []
    for shape,scale,data in layers:
        if not np.isfinite(scale) or scale<=0:
            raise ValueError("Invalid comma model scale")
        raw = np.frombuffer(base64.b64decode(data,validate=True),dtype="i1")
        arrays.append(raw.reshape(shape).astype(np.float32)*scale)
    a,b,c,d = arrays
    return softmax(np.tanh(x@a+b)@c+d,axis=-1)


def quantiles(prob,q=.5):
    """Interpolate within a 50 ms bin centred on a multiple of 50 ms."""
    if not .1<=q<=.9 or prob.shape[-1]!=len(EDGES)+1:
        raise ValueError("Invalid comma distribution or quantile")
    return np.clip(np.clip((q-prob.cumsum(-1)+prob)/np.maximum(prob,1e-10),0,1).sum(-1)*50-25,60,800)


def predict(model,left,right,mark,parse,prior=None):
    width = model["width"]
    if width not in (1,WIDTH):
        raise ValueError("Invalid comma lookahead")
    x = np.asarray(features(left,right[:width],parse,mark=mark),np.float32)
    prob = distribution(model["layers"],x)
    if "short_threshold" in model:
        threshold = model["short_threshold"]
        if not 0<threshold<=1:
            raise ValueError("Invalid short pause threshold")
        if prior is not None and prob[:3].sum()<threshold:
            return prior
    return round(float(quantiles(prob,model.get("quantile",.5))))


def train(x,gaps,epochs):
    import torch
    from torch import nn
    from experiments.archive.phrase_net import pack

    torch.manual_seed(320)
    net = nn.Sequential(nn.Linear(x.shape[1],24),nn.Tanh(),nn.Linear(24,len(EDGES)+1)).cuda()
    optimizer = torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.08,fused=True)
    inputs = torch.as_tensor(x,device="cuda")
    bins = torch.as_tensor(np.searchsorted(EDGES,gaps),device="cuda")
    cdf = (bins[:,None]<=torch.arange(len(EDGES),device="cuda")).float()
    for _ in range(epochs):
        for ids in torch.randperm(len(x),device="cuda").split(512):
            logits = net(inputs[ids])
            cumulative = logits.softmax(1).cumsum(1)[:,:-1]
            loss = (cumulative-cdf[ids]).square().sum(1).mean()+.25*nn.functional.cross_entropy(logits,bins[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return pack([w.detach().cpu().numpy().T for w in net.parameters()])


def old_fit(x,y):
    # Match the rounded robust regression in reading_pause.fit.
    penalty = np.full(x.shape[1],24.)
    penalty[0] = .001
    residual = y-np.median(y)
    for _ in range(12):
        w = 60/np.maximum(60,abs(residual))
        beta = np.linalg.solve((x.T*w)@x+np.diag(penalty),x.T@(w*y))
        residual = y-x@beta
    return np.rint(beta)


def fit(tracks,gaps,one,five,marked,epochs=15):
    if (not len(tracks) or set(tracks)&EXCLUDED or one.shape!=five.shape
            or len(tracks)!=len(gaps) or len(marked)!=len(tracks) or len(one)!=len(tracks) or epochs<1):
        raise ValueError("Invalid inventory matrix")
    legacy = one[:,:len(baseline(",",["a"],"b"))].astype(float)
    predicted = []
    for fold in range(5):
        keep = tracks%5!=fold
        train_book = keep & (tracks<100)
        test = ~keep & (tracks<100)
        if not test.any() or not train_book.any():
            raise ValueError("Insufficient inventory chapters")
        prior = old_fit(legacy[train_book],gaps[train_book])
        values = [gaps[test],np.rint(legacy[test]@prior).clip(60,1600)]
        for x in (one,five,marked):
            probs = distribution(train(x[keep],gaps[keep],epochs),x[test])
            values.extend((np.rint(quantiles(probs)),probs[:,:3].sum(1)))
        predicted.append(np.stack(values,axis=1))
    truth,old,short,p,long,q,extra,r = np.vstack(predicted).T
    print(len(tracks),"training commas,",len(truth),"Frankenstein fold predictions")
    for name,y in (("prior",old),("one",short),("five",long),("marked",extra),
                   ("short",np.where(r>=.6,extra,old))):
        delta = y-truth
        print(name,"MAE",round(abs(delta).mean(),2),"bias",round(delta.mean(),2),
              "over 150",sum(delta>150),"under -150",sum(delta< -150))
    for name,prob in (("one",p),("five",q),("marked",r)):
        for threshold in (.4,.5,.6):
            hit = prob>=threshold
            print(name,threshold,"brief gaps",sum(hit & (truth<125)),"of",sum(hit))
    return [dict(comma_context=dict(tracks=sorted(map(int,set(tracks))),width=n,marked=x is marked,
                                    layers=train(x,gaps,epochs))) for n,x in ((1,one),(WIDTH,five),(WIDTH,marked))]


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","bank","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--jobs",type=int,default=5)
    cli.add_argument("--epochs",type=int,default=15)
    args = cli.parse_args()
    if args.jobs<1 or args.epochs<1 or args.output.exists():
        cli.error("Expected positive job and epoch counts and a fresh output")
    models = fit(*collect(args.corpus,args.bank,args.jobs),args.epochs)
    with args.output.open("x") as out:
        json.dump(models,out,separators=(",",":"))
