#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Select inventory takes jointly by phase-tolerant vowel waveform agreement."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil

import numpy as np

from experiments.archive.bank import RATE, sample_bytes, write_sample
from inference.frontend.text import SILENCE, VOWELS, phone
from experiments.archive.book_cases import audit_bank
from experiments.archive.build_bank import Candidate, SEARCH, cut, edge_spectrum, level_and_pitch
from training.corpus.alignment_io import load_pcm, read_tier
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.finish_bank import serialize
from experiments.archive.mixed_rate import pack
from experiments.archive.speech import pcm_file, read_voice


def candidates(corpus, units, count, limit=20):
    wanted = defaultdict(list)
    for name, u in units.items():
        if count[name] >= 12 and not u.get("loop") and SILENCE not in u["phones"]:
            wanted[tuple(u["phones"])].append(name)
    clips = json.loads((corpus/"clips.json").read_bytes())
    if not clips or any(c["role"]!="inventory" or c["track"] in EXCLUDED for c in clips):
        raise ValueError("Expected inventory only")
    result = defaultdict(list)
    rng = np.random.default_rng(290)
    for clip in clips:
        if clip["anchor_coverage"] < .9:
            continue
        offset = round(RATE*clip["offset_seconds"])
        rows = read_tier(corpus/"textgrids"/(clip["id"]+".TextGrid"), "phones")
        labels = tuple(phone(p) for _,_,p in rows)
        centres = [offset+(round(a*RATE)+round(b*RATE))//2 for a,b,_ in rows]
        for i, left in enumerate(rows):
            for j in range(i+1, min(len(rows),i+6)):
                seq = labels[i:j+1]
                for name in wanted.get(seq,()):
                    u = units[name]
                    start, stop = centres[i], centres[j]
                    delta = stop-start-(u["stop"]-u["start"])
                    if abs(delta)>.011*RATE or (clip["track"],start)==(u["track"],u["source_start"]):
                        continue
                    anchors = tuple(t-start for t in centres[i+1:j])
                    if any(abs(a-b)>.016*RATE for a,b in zip(anchors,u.get("anchors",()),strict=True)):
                        continue
                    item = Candidate(seq,clip["track"],start,stop,
                                     max(offset+round(left[0]*RATE),start-SEARCH),
                                     min(offset+round(rows[j][1]*RATE),stop+SEARCH),
                                     rng.random(),anchors)
                    pool = result[name]
                    pool.append(item)
                    if len(pool)>limit:
                        pool.sort(key=lambda c:c.score)
                        pool.pop()
    return result


def alternative(x, old, item):
    a, b = item.start, item.stop
    levels = [level_and_pitch(x,t) for t in (a,b)]
    for p,(db,hz),side in zip((item.labels[0],item.labels[-1]),levels,("start","end")):
        if p[0] in VOWELS:
            if not (170<hz<260 and -32<db<-9):
                return
        elif abs(db-old["level_"+side])>8 or bool(hz)!=bool(old["pitch_"+side]):
            return
    result = cut(x,item)
    if result is None:
        return
    pcm,start,stop = result
    u = dict(old,track=item.track,source_start=a,source_stop=b,start=start,stop=stop,
             frames=len(pcm),level_start=levels[0][0],level_end=levels[1][0],
             pitch_start=levels[0][1],pitch_end=levels[1][1],band_start=edge_spectrum(x,a),
             band_end=edge_spectrum(x,b),storage_bytes=sample_bytes(len(pcm)))
    if item.anchors:
        u.update(anchors=item.anchors,pitch_anchors=[
            round(level_and_pitch(x,a+t)[1]) if p[0] in VOWELS else 0
            for p,t in zip(item.labels[1:-1],item.anchors,strict=True)])
    if old.get("storage_rate",RATE)!=RATE:
        u.pop("storage_rate")
        packed = pack(u,pcm)
        if not packed:
            return
        u,pcm = packed
    if u["storage_bytes"]<=old["storage_bytes"]:
        return u,pcm


def profile(x, centre, hz, db):
    """Represent four aligned cycles on a common phase grid."""
    if not hz:
        return np.zeros(33,complex),0.,db,1.
    positions = centre + np.arange(-128,128)*RATE/(hz*64)
    left = max(0,int(positions[0]))
    region = x[left:int(positions[-1])+2]
    if len(region)<2:
        raise ValueError("Invalid source anchor")
    cycles = np.interp(positions-left,np.arange(len(region)),region).reshape(4,64)
    cycles -= cycles.mean(axis=1,keepdims=True)
    period = cycles.mean(axis=0)
    stability = np.mean(period**2)/max(1,np.mean(cycles**2))
    fft = np.fft.rfft(period)/max(1,np.linalg.norm(period))
    return fft,1200*np.log2(hz/214),db,1-stability


def distance(a,b):
    f,p,l,r = a
    g,q,m,s = b
    agreement = np.fft.irfft(f[:,None]*g.conj()).max(axis=-1)
    return (5*(1-agreement)+np.minimum(4,abs(p[:,None]-q)/120)
            +abs(l[:,None]-m)/4+2*(r[:,None]+s))


def optimize(options, profiles, pairs, penalty):
    if not np.isfinite(penalty) or penalty<0:
        raise ValueError("Expected nonnegative take change penalty")
    graph = defaultdict(list)
    for a,b,n in pairs:
        if a==b or (len(options[a])==1 and len(options[b])==1):
            continue
        matrix = distance(profiles[a,1],profiles[b,0])
        graph[a].append((b,n,matrix))
        graph[b].append((a,n,matrix.T))
    selected = dict.fromkeys(options,0)
    for _ in range(8):
        changes = 0
        occupied = Counter((opts[selected[name]][0]["track"],opts[selected[name]][0]["source_start"])
                    for name,opts in options.items())
        for name in sorted(graph):
            if len(options[name])==1:
                continue
            cost = sum(n*matrix[:,selected[b]] for b,n,matrix in graph[name])
            cost[1:] += penalty*sum(n for _,n,_ in graph[name])
            keys = [(u["track"],u["source_start"]) for u,_ in options[name]]
            for i,key in enumerate(keys):
                if occupied[key] and i!=selected[name]:
                    cost[i] = np.inf
            best = int(cost.argmin())
            if best!=selected[name]:
                occupied[keys[selected[name]]] -= 1
                occupied[keys[best]] += 1
                selected[name] = best
                changes += 1
        if not changes:
            break
    return selected


def build(corpus,source,graph,output,penalty):
    bank = json.loads((source/'bank.json').read_bytes())
    audit_bank(source,read_voice(source),EXCLUDED)
    units = {u["file"]:u for u in bank["units"]}
    pairs = json.loads(graph.read_bytes())
    count = Counter()
    for a,b,n in pairs:
        count[a] += n
        count[b] += n
    pool = candidates(corpus,units,count)
    options,profiles,cache = {},{},{}
    def audio(track):
        return load_pcm(corpus/"decoded",track,cache)
    for name,u in units.items():
        options[name] = [(u,np.asarray(pcm_file(source,name,raw=True),dtype="<i2"))]
        if not count[name]:
            continue
        for item in pool[name]:
            take = alternative(audio(item.track),u,item)
            if take:
                options[name].append(take)
        for i,(side,edge) in enumerate((("start","start"),("stop","end"))):
            values = [profile(audio(v["track"]),v["source_"+side],v["pitch_"+edge],
                              v["level_"+edge]) for v,_ in options[name]]
            profiles[name,i] = tuple(map(np.array,zip(*values)))
    selected = optimize(options,profiles,pairs,penalty)
    entries = [opts[selected[name]] for name,opts in options.items()]
    print(sum(len(opts)-1 for opts in options.values()),"alternatives",
          sum(bool(i) for i in selected.values()),"new takes")
    output.mkdir()
    (output/"units").mkdir()
    for filename in ("pronunciation.dict","prosody.json","stress.dict","phrase-model.json"):
        shutil.copyfile(source/filename,output/filename)
    for unit,pcm in entries:
        write_sample(output/unit["file"],pcm.tobytes(),unit["key"],unit.get("storage_rate",RATE))
    (output/'bank.json').write_bytes(serialize(bank,entries))
    print(audit_bank(output,read_voice(output),EXCLUDED))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","source","graph","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--penalty",type=float,default=.55)
    args = cli.parse_args()
    build(args.corpus,args.source,args.graph,args.output,args.penalty)
