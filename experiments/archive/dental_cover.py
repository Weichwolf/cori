#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Reserve separate dental and alveolar stop transitions at existing MIDI addresses."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.text import SILENCE, VOWELS, WORD, phone
from experiments.archive.book_cases import audit_bank
from experiments.archive.build_bank import Candidate, SEARCH
from training.corpus.alignment_io import read_tier
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.finish_bank import write_fitted
from experiments.archive.lateral import labels, encode
from experiments.archive.lateral_cover import compatible
from experiments.archive.link_bank import record
from experiments.archive.speech import read_voice, pcm_file
from experiments.archive.transition_usage import replacement_order


def identity(raw):
    seq = tuple(map(phone,raw))
    if "d" not in seq or not all(seq):
        return None
    return seq,tuple(p=="d̪" for p in raw)


def choices(corpus,rows,existing,triples=False):
    known = {identity(raw) for raw in existing.values() if len(raw) in (2,3)}
    groups = defaultdict(list)
    for row in rows:
        origin = round(row["offset_seconds"]*RATE)
        grid = corpus/"textgrids"/(row["id"]+".TextGrid")
        starts = {round(a*RATE) for a,b,w in read_tier(grid,"words") if WORD.fullmatch(w)}
        seq = [(round(a*RATE),round(b*RATE),p) for a,b,p in read_tier(grid,"phones")]
        if triples:
            for i in range(len(seq)-2):
                span = seq[i:i+3]
                raw = [p for _,_,p in span]
                if not any(p.startswith("d") for p in raw):
                    continue
                key = identity(raw)
                if not key or key in known or SILENCE in key[0] or "l" in key[0]:
                    continue
                x,y,z = [origin+(a+b)//2 for a,b,_ in span]
                if min(b-a for a,b,_ in span)<.025*RATE or z-x>.24*RATE:
                    continue
                cost = 1-row["anchor_coverage"]
                groups[key].append(Candidate(key[0],row["track"],x,z,
                                   max(origin+span[0][0],x-SEARCH),
                                   min(origin+span[2][1],z+SEARCH),cost,(y-x,)))
        for (a,b,p),(c,d,q) in zip(seq,seq[1:]):
            if not (p.startswith("d") or q.startswith("d")):
                continue
            key = identity((p,q))
            if not key or key in known or min(b-a,d-c)<.025*RATE:
                continue
            left,right = key[0]
            x = b-round(.021*RATE) if left==SILENCE else (a+b)//2
            y = c+round(.021*RATE) if right==SILENCE else (c+d)//2
            if x-a<.005*RATE or d-y<.005*RATE:
                continue
            across = c in starts
            # Prefer a release into its own word and keep the rest of that
            # vowel free of the following phone.
            cost = 1-row["anchor_coverage"]+.5*(left=="d" and across and right[0] in VOWELS)
            groups[key].append(Candidate(key[0],row["track"],origin+x,origin+y,
                               origin+max(a,x-SEARCH),origin+min(d,y+SEARCH),cost))
    return groups


def build(corpus,source,usage,output,limit,triple_weight=0.):
    if not np.isfinite(triple_weight) or triple_weight<0:
        raise ValueError("Expected nonnegative triple weight")
    audit_bank(source,read_voice(source),EXCLUDED)
    bank = json.loads((source/'bank.json').read_bytes())
    model = json.loads((source/"phrase-model.json").read_bytes())
    rows = json.loads((corpus/"clips.json").read_bytes())
    units = bank["units"]
    tags = labels(corpus,units,"d")
    if (model.get("dental_d")!=encode(tags,"d̪") or model.get("phone_boundaries")
            or set(usage["tracks"])!={r["track"] for r in rows} or limit<1):
        raise ValueError("Expected matching dental profile and inventory")
    pool = choices(corpus,rows,tags,triple_weight>0)
    slots = [i for i in replacement_order(units,usage["counts"])
             if i not in tags and "l" not in units[i]["phones"]
             and not usage["counts"].get(units[i]["file"],0)]
    cache,changes = {},{}
    print(len(slots),"unused slots")
    def priority(item):
        (key,_),options = item
        if len(key)==3:
            return -len(options)*triple_weight
        return -len(options)*(2 if key[0]=="d" and key[1][0] in VOWELS else 1)
    for (key,flags),options in sorted(pool.items(),key=priority):
        if len(options)<4:
            continue
        if len(changes)>=limit:
            break
        result = record(corpus,cache,key,options)
        if not result:
            continue
        unit,pcm = result
        if any(label[0] in VOWELS and not 150<=unit[field]<=280
               for label,field in zip((key[0],key[-1]),("pitch_start","pitch_end"),strict=True)):
            continue
        slot = next((i for i in slots if compatible(units,i,key)),None)
        if slot is None:
            continue
        slots.remove(slot)
        old = units[slot]
        unit.update({k:old[k] for k in ("file","key","velocity","selector")})
        print(unit["file"],old["phones"],key,flags,len(options))
        units[slot] = unit
        changes[slot] = pcm
    bank["context_samples"] = sum(len(u["phones"])>2 for u in units)
    model["dental_d"] = encode(labels(corpus,units,"d"),"d̪")
    model["dark_l"] = encode(labels(corpus,units))
    entries = [(u,changes[i] if i in changes else np.asarray(pcm_file(source,u["file"],raw=True),dtype="<i2"))
               for i,u in enumerate(units)]
    output.mkdir()
    (output/"units").mkdir()
    for name in ("stress.dict","pronunciation.dict","prosody.json","english.udpipe"):
        if (source/name).exists():
            shutil.copyfile(source/name,output/name)
    (output/"phrase-model.json").write_text(json.dumps(model,ensure_ascii=False,separators=(",",":")))
    write_fitted(output,bank,entries,sum(p.stat().st_size for p in output.glob("*.json")))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus","source","usage","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--limit",type=int,default=48)
    cli.add_argument("--triple-weight",type=float,default=0.)
    args = cli.parse_args()
    build(args.corpus,args.source,json.loads(args.usage.read_bytes()),args.output,args.limit,args.triple_weight)
