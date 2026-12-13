#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fill missing clear and dark lateral pairs in rarely used bank slots."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, phone
from experiments.archive.book_cases import audit_bank
from experiments.archive.build_bank import Candidate, SEARCH
from training.corpus.alignment_io import read_tier
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.finish_bank import write_fitted
from experiments.archive.lateral import labels, encode
from experiments.archive.link_bank import record
from experiments.archive.speech import read_voice, pcm_file
from experiments.archive.transition_usage import replacement_order


def pair(labels):
    phones = tuple(map(phone,labels))
    if "l" not in phones:
        return None
    j = phones.index("l")
    if not phones[1-j] or phones[1-j][0] not in VOWELS:
        return None
    return phones,labels[j]=="ɫ"


def missing(corpus,rows,tags):
    known = {pair(raw) for raw in tags.values() if len(raw)==2}
    pool = defaultdict(list)
    for row in rows:
        origin = round(row["offset_seconds"]*RATE)
        grid = corpus/"textgrids"/(row["id"]+".TextGrid")
        seq = [(round(a*RATE),round(b*RATE),p) for a,b,p in read_tier(grid,"phones")]
        for (a,b,p),(c,d,q) in zip(seq,seq[1:]):
            if p not in ("l","ɫ","ʎ") and q not in ("l","ɫ","ʎ"):
                continue
            key = pair((p,q))
            if not key or key in known or min(b-a,d-c)<.035*RATE:
                continue
            x,y = origin+(a+b)//2,origin+(c+d)//2
            pool[key].append(Candidate(key[0],row["track"],x,y,x-SEARCH,y+SEARCH,1-row["anchor_coverage"]))
    return pool


def compatible(units,slot,labels):
    """Keep every previous MIDI address and avoid same-key adjacent notes."""
    key = units[slot]["key"]
    return all(i==slot or u["key"]!=key or
               (u["phones"][-1]!=labels[0] and u["phones"][0]!=labels[-1])
               for i,u in enumerate(units))


def build(corpus,source,usage,output):
    audit_bank(source,read_voice(source),EXCLUDED)
    bank = json.loads((source/'bank.json').read_bytes())
    model = json.loads((source/"phrase-model.json").read_bytes())
    rows = json.loads((corpus/"clips.json").read_bytes())
    units = bank["units"]
    tags = labels(corpus,units)
    if (model.get("dark_l")!=encode(tags) or model.get("phone_boundaries")
            or set(usage["tracks"])!={r["track"] for r in rows}):
        raise ValueError("Inventory or bank tag mismatch")
    pool = missing(corpus,rows,tags)
    slots = [i for i in replacement_order(units,usage["counts"])
             if i not in tags and not usage["counts"].get(units[i]["file"],0)]
    cache,changes = {},{}
    print(len(slots),"unused slots")
    for (key,dark),options in sorted(pool.items(),key=lambda item:-len(item[1])):
        if len(options)<5:
            continue
        result = record(corpus,cache,key,options)
        if not result:
            continue
        unit,pcm = result
        if min(unit["pitch_start"],unit["pitch_end"])<155 or max(unit["pitch_start"],unit["pitch_end"])>285:
            continue
        slot = next((i for i in slots if units[i]["storage_bytes"]>=unit["storage_bytes"]
                     and compatible(units,i,key)),None)
        if slot is None:
            continue
        slots.remove(slot)
        old = units[slot]
        unit.update({k:old[k] for k in ("file","key","velocity","selector")})
        print(unit["file"],old["phones"],key,dark,len(options))
        units[slot] = unit
        changes[slot] = pcm
    bank["context_samples"] = sum(len(u["phones"])>2 for u in units)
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
    for name in ("corpus","source","usage","output"):
        cli.add_argument(name,type=Path)
    args = cli.parse_args()
    build(args.corpus,args.source,json.loads(args.usage.read_bytes()),args.output)
