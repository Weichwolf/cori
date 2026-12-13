#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Allocate looped vowels by coverage of text-predicted pitch and adjacent spectra."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

import numpy as np

from experiments.archive.bank import RATE, write_sample
from inference.frontend.text import phone
from experiments.archive.book_cases import audit_bank
from training.corpus.alignment_io import load_pcm, read_tier
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.expressive_midi import Expression
from experiments.archive.finish_bank import serialize, sustain
from experiments.archive.pitch_feedback import contour
from experiments.archive.speech import pcm_file, read_voice


def inventory(corpus, contexts):
    clips = json.loads((corpus/"clips.json").read_bytes())
    if not clips or any(r["role"]!="inventory" or r["track"] in EXCLUDED for r in clips):
        raise ValueError("Expected isolated inventory")
    ids = {r["id"]:r["track"] for r in clips}
    if not contexts or any(r["track"]!=ids.get(r["id"]) for r in contexts):
        raise ValueError("Unexpected hold context")
    return clips


def sources(corpus, clips, labels):
    regions = defaultdict(list)
    for c in clips:
        if c["anchor_coverage"]<.90:
            continue
        origin = round(c["offset_seconds"]*RATE)
        for a,b,p in read_tier(corpus/"textgrids"/(c["id"]+".TextGrid"),"phones"):
            label = phone(p)
            if label in labels and b-a >= .12:
                half = min(round(.05*RATE),int((b-a)*RATE/2)-660)
                regions[label].append((c["track"],origin+round((a+b)*RATE/2),half))
    return regions


def takes(corpus, label, regions, cache, seed):
    for i in seed.permutation(len(regions))[:400]:
        track,centre,half = regions[i]
        x = load_pcm(corpus/"decoded",track,cache)
        take = sustain(x,label,track,centre,half)
        if take is None:
            continue
        u,pcm = take
        pitch,level = contour(pcm,np.arange(550,len(pcm)-550,220))
        if (np.isfinite(pitch).all() and np.ptp(pitch)<150 and np.ptp(level)<7
                and u["loop"][1]-u["start"]>.065*RATE):
            yield take


def costs(expr, rows, pool):
    """Approximate two joins, pitch-wheel headroom and time spent repeating PCM."""
    units = [unit for unit,_ in pool]
    left = [expr.units[r[0]] for r in rows]
    right = [expr.units[r[2]] for r in rows]
    goal,ms = np.array([r[3:] for r in rows]).T
    loss = np.zeros((len(rows),len(pool)))
    for side,neighbours in enumerate((left,right)):
        incoming = side==0
        spec = np.stack([expr.flank(u,not incoming) for u in neighbours])
        flank = np.stack([expr.analyse_flank(x,u["start"]+round(.014*RATE) if incoming
                    else u["stop"]-round(.014*RATE)) for u,x in pool])
        mismatch = np.std(spec[:,None,:]-flank,axis=2)
        loss += .65*mismatch+2*np.maximum(0,mismatch-7.5)
        source = "start" if incoming else "end"
        dest = "end" if incoming else "start"
        hz = np.array([u["pitch_"+source] for u in units])
        adjacent = np.array([u["pitch_"+dest] for u in neighbours])
        loss += abs(adjacent[:,None]-hz)/22
        loss += .6*np.maximum(0,abs(12*np.log2(goal[:,None]/hz))-.45)
        level = np.array([u["level_"+source] for u in units])
        ambient = np.array([u["level_"+dest] for u in neighbours])
        loss += abs(ambient[:,None]-level)/5
    until = np.array([(u["loop"][1]-u["start"])*1000/RATE for u in units])
    return loss+np.maximum(0,ms[:,None]-until)/45


def assign(loss, allowed):
    """Improve the best available take for each request by exchanging one slot."""
    current = np.arange(len(allowed))
    if (loss.ndim!=2 or allowed.ndim!=2 or loss.shape[1]!=allowed.shape[1]
            or allowed.shape[0]>allowed.shape[1] or not np.all(np.diag(allowed))
            or not np.isfinite(loss).all()):
        raise ValueError("Inconsistent pool size")
    for _ in range(6):
        before = current.copy()
        for j in range(len(current)):
            others = np.delete(current,j)
            eligible = allowed[j].copy()
            eligible[others] = False
            existing = loss[:,others].min(1,initial=np.inf)
            totals = np.minimum(existing[:,None],loss).sum(0)
            winner = np.argmin(np.where(eligible,totals,np.inf))
            if totals[winner]<totals[current[j]]-1e-6:
                current[j] = winner
        if np.array_equal(before,current):
            break
    return current


def build(corpus,source,context,output):
    voice = read_voice(source)
    audit_bank(source,voice,EXCLUDED)
    model = Expression(voice,source)
    rows = json.loads(context.read_bytes())
    clips = inventory(corpus,rows)
    labels = defaultdict(list)
    bank = json.loads((source/'bank.json').read_bytes())
    entries = [(u,np.asarray(pcm_file(source,u["file"],raw=True),dtype="<i2")) for u in bank["units"]]
    for i,(u,x) in enumerate(entries):
        if u.get("nucleus"):
            labels[u["phones"][0]].append(i)
    groups = defaultdict(list)
    for row in rows:
        for request in row["holds"]:
            groups[model.units[request[1]]["phones"][0]].append(request)
    regions = sources(corpus,clips,labels)
    cache = {}
    rng = np.random.default_rng(450)
    for label,slots in sorted(labels.items()):
        if not groups[label]:
            continue
        pool = [entries[i] for i in slots]
        for u,x in takes(corpus,label,regions[label],cache,rng):
            if len(pool)>=len(slots)+100:
                break
            pool.append((u,x))
        loss = costs(model,groups[label],pool)
        cap = np.array([max(10560,entries[i][0]["storage_bytes"]) for i in slots])
        size = np.array([u["storage_bytes"] for u,_ in pool])
        allowed = cap[:,None]>=size
        selected = assign(loss,allowed)
        print(label,len(slots),len(pool),len(groups[label]),sum(selected>=len(slots)),
              round(loss[:,:len(slots)].min(1).mean(),3),round(loss[:,selected].min(1).mean(),3),
              flush=True)
        for i,j in zip(slots,selected,strict=True):
            u,x = pool[j]
            attrs = {k:entries[i][0][k] for k in ("file","selector","velocity","key")}
            entries[i] = dict(u,**attrs),x
    output.mkdir()
    (output/"units").mkdir()
    for name in ("phrase-model.json","prosody.json","pronunciation.dict","stress.dict","english.udpipe"):
        if (source/name).exists():
            shutil.copyfile(source/name,output/name)
    for u,x in entries:
        write_sample(output/u["file"],x.tobytes(),u["key"],u.get("storage_rate",RATE))
    (output/'bank.json').write_bytes(serialize(bank,entries))
    print(audit_bank(output,read_voice(output),EXCLUDED))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","source","context","output"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    build(args.corpus,args.source,args.context,args.output)
