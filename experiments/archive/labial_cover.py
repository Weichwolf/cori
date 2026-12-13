#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Record rounded stops and the following vowel in one MIDI note."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, WORD, phone
from experiments.archive.book_cases import audit_bank
from experiments.archive.build_bank import Candidate, SEARCH
from training.corpus.alignment_io import read_tier
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.finish_bank import write_fitted
from experiments.archive.lateral_cover import compatible
from experiments.archive.link_bank import record
from experiments.archive.speech import read_voice, pcm_file
from experiments.archive.transition_usage import replacement_order


def choices(corpus,rows):
    if any(r["track"] in EXCLUDED or r["role"]!="inventory" for r in rows):
        raise ValueError("Expected inventory only")
    groups = defaultdict(list)
    for row in rows:
        origin = round(row["offset_seconds"]*RATE)
        grid = corpus/"textgrids"/(row["id"]+".TextGrid")
        seq = [(round(a*RATE),round(b*RATE),p) for a,b,p in read_tier(grid,"phones")]
        if not any("ʷ" in p for a,b,p in seq):
            continue
        starts = {round(a*RATE) for a,b,w in read_tier(grid,"words") if WORD.fullmatch(w)}
        for (a,b,p),(c,d,q) in zip(seq,seq[1:]):
            if "ʷ" not in p or b!=c or c in starts or min(b-a,d-c)<.04*RATE:
                continue
            stop,vowel = phone(p),phone(q)
            if stop not in ("k","t","ɡ") or not vowel or vowel[0] not in VOWELS:
                continue
            key = (stop,"w",vowel)
            # The aligner marks one stop. Keep its release intact and
            # place a virtual glide anchor just before the vowel.
            x,y,z = a+(b-a)//4,b-(b-a)//6,(c+d)//2
            groups[key].append(Candidate(key,row["track"],origin+x,origin+z,
                               origin+max(a,x-SEARCH),origin+min(d,z+SEARCH),
                               1-row["anchor_coverage"],(y-x,)))
    return groups


def build(corpus,source,usage,output,limit,max_use,*,missing_only=True):
    audit_bank(source,read_voice(source),EXCLUDED)
    bank = json.loads((source/'bank.json').read_bytes())
    model = json.loads((source/"phrase-model.json").read_bytes())
    rows = json.loads((corpus/"clips.json").read_bytes())
    units = bank["units"]
    if (model.get("phone_boundaries") or model.get("labial_glides")
            or set(usage["tracks"])!={r["track"] for r in rows} or limit<1 or max_use<0):
        raise ValueError("Expected matching base bank and inventory")
    pool = choices(corpus,rows)
    pairs = {tuple(u["phones"]) for u in units if len(u["phones"])==2}
    slots = [i for i in replacement_order(units,usage["counts"])
             if not {"d","l"}.intersection(units[i]["phones"])
             and usage["counts"].get(units[i]["file"],0)<=max_use]
    cache,changes = {},{}
    for key,options in sorted(pool.items(),key=lambda item:-len(item[1])):
        if len(changes)>=limit or len(options)<4:
            break
        if missing_only and key[:2] in pairs and key[1:] in pairs:
            continue
        slot = next((i for i in slots if compatible(units,i,key)),None)
        if slot is None:
            continue
        old = units[slot]
        if missing_only:
            # Keep the same page budget so unrelated notes stay intact.
            options = [e for e in options if (e.stop-e.start+.012*RATE)*2+600<=old["storage_bytes"]]
            if not options:
                continue
        result = record(corpus,cache,key,options)
        if not result or not 150<=result[0]["pitch_end"]<=280:
            continue
        unit,pcm = result
        if missing_only and unit["storage_bytes"]>old["storage_bytes"]:
            continue
        slots.remove(slot)
        unit.update({k:old[k] for k in ("file","key","velocity","selector")})
        unit["word_mask"] = 0
        print(unit["file"],old["phones"],key,len(options))
        units[slot] = unit
        changes[slot] = pcm
    if not changes:
        raise ValueError("No compatible recordings")
    bank["context_samples"] = sum(len(u["phones"])>2 for u in units)
    model["labial_glides"] = True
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
    cli.add_argument("--limit",type=int,default=6)
    cli.add_argument("--max-use",type=int,default=0)
    cli.add_argument("--include-covered",action="store_true")
    args = cli.parse_args()
    build(args.corpus,args.source,json.loads(args.usage.read_bytes()),args.output,args.limit,args.max_use,
          missing_only=not args.include_covered)
