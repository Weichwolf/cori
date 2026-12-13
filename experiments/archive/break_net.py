#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Estimate internal pause probabilities on inventory clauses across readings."""

import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import zlib

import numpy as np
from scipy.special import expit

from experiments.archive.breath_group import design
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.phrase_net import pack


def inputs(words,parse,book=0):
    values,_ = design(words,parse)
    # Let each position see competing splits and distinguish the four readings.
    times = values[:,-18:-16]
    balance = abs(times[:,0]-times[:,1])
    middle = np.min(times,axis=1)
    return np.column_stack((values,balance,balance-balance.min(),middle.max()-middle,
                            *[np.full(len(values),book==j) for j in (1,2,3)])).astype(np.float32)


def extract(batch):
    from inference.frontend.text import WORD
    from training.corpus.alignment_io import read_tier
    from experiments.archive.clause_syntax import parser
    from experiments.archive.phrase_break import training_rows
    root,grammar,clips = batch
    parse = parser(grammar)
    rows = []
    for row in clips:
        path = root/"textgrids"/(row["id"]+".TextGrid")
        aligned = [(a,b,w) for a,b,w in read_tier(path,"words") if WORD.fullmatch(w)]
        for kind,words,gaps in training_rows(row["text"],aligned,lambda *_:None):
            if kind=="clause":
                track = row["track"]
                rows.append((track,inputs(words,parse,track//100),gaps[1:-1]))
    return rows


def signature(root,grammar,jobs):
    """The worker count also determines the order presented to AdamW."""
    digest = sha256(f"break-net-1-{jobs}".encode())
    for path in (root/"clips.json",grammar):
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def collect(root,grammar,output,jobs):
    clips = json.loads((root/"clips.json").read_bytes())
    if not clips or any(c["role"]!="inventory" or c["track"] in EXCLUDED for c in clips):
        raise ValueError("Expected inventory chapters only")
    batches = [(root,grammar,clips[i::jobs]) for i in range(jobs)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = [item for batch in pool.map(extract,batches) for item in batch]
    tracks,x,y = zip(*rows)
    with output.open("xb") as f:
        np.savez(f,tracks=tracks,sizes=list(map(len,y)),x=np.vstack(x),gaps=np.concatenate(y),
                 signature=signature(root,grammar,jobs))
    print(len(rows),"clauses",sum(map(len,y)),"boundaries",x[0].shape[1],"features")


def compact(layers):
    """Compress the int8 input projection when this saves catalogue space."""
    result = []
    for shape,scale,encoded in layers:
        compressed = ":"+base64.b64encode(zlib.compress(base64.b64decode(encoded))).decode("ascii")
        result.append([shape,scale,min((encoded,compressed),key=len)])
    return result


def probabilities(x,layers):
    weights = []
    for shape,scale,encoded in layers:
        if not np.isfinite(scale) or scale<=0:
            raise ValueError("Invalid pause network scale")
        if encoded.startswith(":"):
            data = zlib.decompress(base64.b64decode(encoded[1:],validate=True))
        else:
            data = base64.b64decode(encoded,validate=True)
        raw = np.frombuffer(data,dtype="i1")
        weights.append(raw.reshape(shape).astype(np.float32)*scale)
    a,b,c,d = weights
    return expit((np.tanh(x@a+b)@c+d).ravel())


def cut(words,parse,model):
    threshold = model.get("threshold",.5)
    if not 0<threshold<=1:
        raise ValueError("Expected a pause probability in (0,1]")
    if len(words)<4:
        return None
    p = probabilities(inputs(words,parse),model["layers"])
    i = int(p.argmax())
    return i+2 if p[i]>=threshold else None


def fit(x,y,epochs):
    import torch
    from torch import nn

    torch.manual_seed(719)
    network = nn.Sequential(nn.Linear(x.shape[1],14),nn.Tanh(),nn.Linear(14,1)).cuda()
    optimizer = torch.optim.AdamW(network.parameters(),lr=.007,weight_decay=.05,fused=True)
    features = torch.tensor(x,device="cuda")
    labels = torch.tensor(y,dtype=torch.float32,device="cuda")
    for epoch in range(1,epochs+1):
        for batch in torch.randperm(len(x),device="cuda").split(1024):
            logits = network(features[batch]).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(logits,labels[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        yield epoch,pack([w.detach().cpu().numpy().T for w in network.parameters()])


def train(matrix,epochs=28):
    with np.load(matrix) as data:
        tracks,sizes,x,gaps = (data[k] for k in ("tracks","sizes","x","gaps"))
    if (set(tracks)&EXCLUDED or not len(tracks) or len(sizes)!=len(tracks)
            or sum(sizes)!=len(gaps) or min(sizes)<1 or x.shape!=(len(gaps),154)
            or not np.isfinite(x).all() or not np.isfinite(gaps).all() or epochs<1):
        raise ValueError("Expected inventory-only clauses")
    labels = gaps>=120
    by_word = np.repeat(tracks,sizes)
    held = by_word%5==0
    test = held & (by_word<100)
    if not labels[test].any() or not labels[~held].any():
        raise ValueError("Missing pauses in chapter split")
    best = np.inf
    for epoch,layers in fit(x[~held],labels[~held],epochs):
        p = probabilities(x[test],layers).clip(1e-7,1-1e-7)
        loss = -np.mean(np.log(np.where(labels[test],p,1-p)))
        if loss<best:
            chosen,best = epoch,loss
            print("Selection",epoch,float(loss),flush=True)
    # Report one candidate per clause, including clauses with no pause.
    results = []
    for fold in range(5):
        train_mask = by_word%5!=fold
        selected = (tracks%5==fold)&(tracks<100)
        for _,layers in fit(x[train_mask],labels[train_mask],chosen):
            pass
        mask = np.repeat(selected,sizes)
        p = probabilities(x[mask],layers)
        observed = gaps[mask]
        first = 0
        for size in sizes[selected]:
            j = first+int(np.argmax(p[first:first+size]))
            results.append((p[j],observed[j]))
            first += size
    p,g = np.array(results).T
    print(len(results),"Frankenstein clauses")
    for threshold in (.2,.3,.4,.45,.5,.55,.6):
        group = g[p>=threshold]
        if len(group):
            print(threshold,len(group),sum(group>=120),np.percentile(group,[25,50,75]))
    for _,layers in fit(x,labels,chosen):
        pass
    return dict(tracks=sorted(set(tracks.tolist())),layers=compact(layers),epochs=chosen)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus","grammar","matrix","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--jobs",type=int,default=4)
    args = cli.parse_args()
    if not args.matrix.exists():
        collect(args.corpus,args.grammar,args.matrix,args.jobs)
    else:
        with np.load(args.matrix) as data:
            if ("signature" not in data or
                    str(data["signature"])!=signature(args.corpus,args.grammar,args.jobs)):
                cli.error("Incompatible cached training inputs. Supply a fresh matrix path.")
    result = train(args.matrix)
    with args.output.open("x") as f:
        json.dump(result,f,separators=(",",":"))
