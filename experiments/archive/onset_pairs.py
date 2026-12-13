#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Replace cross-word consonant-vowel recordings with same-word onsets."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

import numpy as np

from experiments.archive.bank import RATE, sample_bytes
from inference.frontend.text import SILENCE, VOWELS, WORD, phone
from experiments.archive.book_cases import audit_bank
from experiments.archive.build_bank import Candidate, SEARCH, cut, edge_spectrum, level_and_pitch
from training.corpus.alignment_io import load_pcm, read_tier
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.finish_bank import write_fitted
from experiments.archive.speech import read_voice, pcm_file


def collect(corpus,units,lateral):
    rows = json.loads((corpus/"clips.json").read_bytes())
    if not rows or any(r["role"]!="inventory" or r["track"] in EXCLUDED for r in rows):
        raise ValueError("Expected inventory chapters")
    waiting = defaultdict(list)
    for u in units:
        p = u["phones"]
        if (len(p)==2 and p[0]!=SILENCE and p[0][0] not in VOWELS and p[1][0] in VOWELS
                and not (u.get("loop") or u.get("inhale") or u.get("lexemes"))
                and (not lateral or p[0]=="l")):
            waiting[u["track"]].append(u)
    wanted = {}
    for row in rows:
        origin = round(row["offset_seconds"]*RATE)
        end = origin+round(row["duration"]*RATE)
        pending = [u for u in waiting[row["track"]] if origin<=u["source_start"]<end]
        if not pending:
            continue
        grid = corpus/"textgrids"/(row["id"]+".TextGrid")
        starts = [origin+round(a*RATE) for a,b,w in read_tier(grid,"words") if WORD.fullmatch(w)]
        for u in pending:
            if any(u["source_start"]<t<=u["source_stop"] for t in starts):
                wanted[u["file"]] = tuple(u["phones"])
    keys = set(wanted.values())
    pool = defaultdict(list)
    for row in rows:
        grid = corpus/"textgrids"/(row["id"]+".TextGrid")
        starts = {round(a*RATE) for a,b,w in read_tier(grid,"words") if WORD.fullmatch(w)}
        origin = round(row["offset_seconds"]*RATE)
        seq = [(round(a*RATE),round(b*RATE),phone(p),p) for a,b,p in read_tier(grid,"phones")]
        for (a,b,p,raw),(c,d,q,_) in zip(seq,seq[1:]):
            if (p,q) not in keys or c in starts or raw=="ɫ" or min(b-a,d-c)<.035*RATE:
                continue
            x,y = (a+b)//2,(c+d)//2
            preference = 0 if a in starts else 1
            pool[p,q].append(Candidate((p,q),row["track"],origin+x,origin+y,
                              origin+x-SEARCH,origin+y+SEARCH,
                              preference+3*(1-row["anchor_coverage"])))
    return wanted,pool


def choose(corpus,cache,u,options,used):
    """Prefer stable voicing and preserve the typical duration and level."""
    target = max(u["stop"]-u["start"],.080*RATE)
    def distance(c):
        return c.score+abs(c.stop-c.start-target)/(.025*RATE)
    def quality(c):
        audio = load_pcm(corpus/"decoded",c.track,cache)
        level,hz = level_and_pitch(audio,c.stop)
        score = distance(c)+abs(hz-215)/24+abs(level-u["level_end"])/6
        if c.labels[0] in ("l","m","n"):
            left,pitch = level_and_pitch(audio,c.start)
            score += abs(pitch-hz)/20+abs(left-u["level_start"])/6
        return score
    shortlist = sorted(options,key=distance)[:48]
    for c in sorted(shortlist,key=quality):
        if (c.track,c.start) in used:
            continue
        audio = cache[c.track]
        level,pitch = level_and_pitch(audio,c.stop)
        if not 165<=pitch<=265 or level< -36:
            continue
        left,hz = level_and_pitch(audio,c.start)
        if c.labels[0] in ("l","m","n") and (abs(hz-pitch)>50 or left< -38):
            continue
        result = cut(audio,c)
        if result is None:
            continue
        pcm,start,stop = result
        take = dict(u,track=c.track,source_start=c.start,source_stop=c.stop,
                    start=start,stop=stop,frames=len(pcm),storage_bytes=sample_bytes(len(pcm)),
                    pitch_start=hz,pitch_end=pitch,level_start=left,level_end=level,
                    band_start=edge_spectrum(audio,c.start),band_end=edge_spectrum(audio,c.stop))
        take.pop("storage_rate",None)
        used.add((c.track,c.start))
        return take,pcm


def build(corpus,source,output,lateral):
    audit_bank(source,read_voice(source),EXCLUDED)
    bank = json.loads((source/'bank.json').read_bytes())
    model = json.loads((source/"phrase-model.json").read_bytes())
    if model.get("dark_l") or model.get("phone_boundaries"):
        raise ValueError("Derive source tags after exchanging recordings")
    units = bank["units"]
    wanted,pool = collect(corpus,units,lateral)
    cache,entries = {},[]
    used = {(u["track"],u["source_start"]) for u in units}
    count = 0
    for u in units:
        key = wanted.get(u["file"])
        replacement = choose(corpus,cache,u,pool[key],used) if key else None
        if replacement:
            new,_ = replacement
            print(u["file"],key,len(pool[key]),new["track"],new["source_start"])
            count += 1
            entries.append(replacement)
        else:
            entries.append((u,np.asarray(pcm_file(source,u["file"],raw=True),dtype="<i2")))
    print(count,"replaced out of",len(wanted))
    output.mkdir()
    (output/"units").mkdir()
    for name in ("phrase-model.json","stress.dict","pronunciation.dict","prosody.json","english.udpipe"):
        if (source/name).exists():
            shutil.copyfile(source/name,output/name)
    write_fitted(output,bank,entries,sum(p.stat().st_size for p in output.glob("*.json")),reserve=1000)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","source","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--lateral",action="store_true")
    args = cli.parse_args()
    build(args.corpus,args.source,args.output,args.lateral)
