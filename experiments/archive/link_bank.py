#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Cover frequent word boundaries with a single four-phone recording."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

import numpy as np

from experiments.archive.bank import RATE, join_weight, sample_address, sample_bytes, write_sample
from inference.frontend.text import SILENCE, VOWELS, WORD, phone
from experiments.archive.book_cases import audit_bank
from experiments.archive.build_bank import BANK_RESERVE, SEARCH, Candidate, cut, edge_spectrum, level_and_pitch
from training.corpus.alignment_io import load_pcm, read_tier
from experiments.archive.mixed_rate import pack
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.region_layout import allocate
from experiments.archive.speech import pcm_file, read_voice
from experiments.archive.transition_usage import replacement_order


def gather(corpus,usage):
    rows = json.loads((corpus/"clips.json").read_bytes())
    if (not rows or any(r["role"]!="inventory" or r["track"] in RESERVED for r in rows)
            or set(usage["tracks"])!={r["track"] for r in rows}):
        raise ValueError("Expected matching inventory chapters only")
    wanted = {tuple(k):count for k,count in usage["missing"] if count>=8}
    pool = defaultdict(list)
    for row in rows:
        grid = corpus/"textgrids"/(row["id"]+".TextGrid")
        starts = {round(a*RATE) for a,b,w in read_tier(grid,"words") if WORD.fullmatch(w)}
        origin = round(row["offset_seconds"]*RATE)
        seq = [(round(a*RATE),round(b*RATE),phone(p)) for a,b,p in read_tier(grid,"phones")]
        for i in range(2,len(seq)-1):
            if seq[i][0] not in starts:
                continue
            parts = seq[i-2:i+2]
            key = tuple(p for _,_,p in parts)
            if key not in wanted or SILENCE in key:
                continue
            start,a,b,end = [origin+(l+r)//2 for l,r,_ in parts]
            margin = origin+parts[0][0],origin+parts[-1][1]
            if min(start-margin[0],margin[1]-end)<.004*RATE or not .09*RATE<end-start<.45*RATE:
                continue
            pool[key].append(Candidate(key,row["track"],start,end,max(start-SEARCH,margin[0]),
                                      min(end+SEARCH,margin[1]),1-row["anchor_coverage"],(a-start,b-start)))
    # Give extra weight to avoiding joins on the two internal voiced phones.
    def benefit(key):
        return wanted[key]*sum(join_weight(p) for p in key[1:3])
    return [(key,pool[key]) for key in sorted(pool,key=lambda k:(-benefit(k),k)) if len(pool[key])>=3]


def record(corpus,cache,key,entries,quantile=.5):
    typical = np.quantile([e.stop-e.start for e in entries],quantile)

    def coarse(e):
        return abs(e.stop-e.start-typical)/(.050*RATE)+.6*(e.track>=100)+3*e.score

    def quality(e):
        x = load_pcm(corpus/"decoded",e.track,cache)
        cost = coarse(e)
        for t,p in zip((e.start,*(e.start+a for a in e.anchors),e.stop),key,strict=True):
            if join_weight(p)>1:
                db,hz = level_and_pitch(x,t)
                cost += abs(hz-214)/60+max(0,-34-db)/6
        return cost

    for e in sorted(sorted(entries,key=coarse)[:16],key=quality):
        audio = cache[e.track]
        result = cut(audio,e)
        if result is None:
            continue
        pcm,start,stop = result
        l,p = level_and_pitch(audio,e.start)
        r,q = level_and_pitch(audio,e.stop)
        unit = dict(phones=list(key),track=e.track,source_start=e.start,source_stop=e.stop,
                    start=start,stop=stop,frames=len(pcm),pitch_start=p,pitch_end=q,
                    level_start=l,level_end=r,anchors=list(e.anchors),
                    pitch_anchors=[round(level_and_pitch(audio,e.start+t)[1]) if label[0] in VOWELS else 0
                                   for t,label in zip(e.anchors,key[1:-1],strict=True)],
                    band_start=edge_spectrum(audio,e.start),band_end=edge_spectrum(audio,e.stop),
                    storage_bytes=sample_bytes(len(pcm)))
        return unit,pcm
    return None


def build(corpus,source,usage,dest,count,normalize=False,link_weight=0,*,vowels=False,profiles=None,long_words=False,held=False):
    if sum((held,long_words,vowels))>1:
        raise ValueError("Choose only one recording selection mode")
    if link_weight < 0:
        raise ValueError("Expected nonnegative word link weight")
    audit_bank(source,read_voice(source),RESERVED)
    data = json.loads((source/'bank.json').read_bytes())
    units = data["units"]
    slots = replacement_order(units,usage["counts"])
    if not 0<count<=len(slots):
        raise ValueError("Insufficient replaceable regions")
    if normalize:
        from experiments.archive.phone_envelope import learn, match
        from experiments.archive.transition_spectrum import learn_transitions, prepare
        if profiles is None:
            phones = learn(corpus)
            transitions = learn_transitions(corpus)
        else:
            phones,transitions = profiles
    cache,changes = {},{}
    if held:
        from experiments.archive.held_takes import candidates
        groups = candidates(corpus,usage)
    elif long_words:
        from experiments.archive.word_takes import candidates
        groups = candidates(corpus,usage,units)
    elif vowels:
        from experiments.archive.vowel_usage import candidates
        groups = candidates(corpus,usage)
    else:
        groups = ((key,entries,.5) for key,entries in gather(corpus,usage))
    for key,entries,quantile in groups:
        result = record(corpus,cache,key,entries,quantile)
        if result is None:
            continue
        unit,pcm = result
        if held:
            unit["held_take"] = True
        if long_words or held:
            unit["word_mask"] = 0
        index = slots[len(changes)]
        old = units[index]
        unit.update({k:old[k] for k in ("file","key","velocity","selector")})
        if normalize:
            pcm = match(pcm.astype(float),unit,phones,True)
            pcm = prepare(pcm.astype(float),unit,transitions)
        units[index] = unit
        changes[unit["file"]] = pcm
        if len(changes)==count:
            break
    if len(changes)!=count:
        raise ValueError("Insufficient contiguous source recordings")

    def encoded():
        pages = sum(u["storage_bytes"] for u in units)
        data.update(sample_page_bytes=pages,worst_case_footprint_bytes=pages+BANK_RESERVE,
                    pcm_bytes=sum(2*u["frames"]*u.get("storage_rate",RATE)//RATE for u in units),
                    context_samples=sum(len(u["phones"])>2 for u in units))
        return json.dumps(data,ensure_ascii=False,separators=(",",":")).encode()

    model = json.loads((source/"phrase-model.json").read_bytes())
    if held:
        model["held_take_ms"] = 40
    if link_weight:
        model["link_weight"] = link_weight
    else:
        model.pop("link_weight",None)
    phrase = json.dumps(model,ensure_ascii=False,separators=(",",":")).encode()
    metadata = (source/"prosody.json").stat().st_size + len(phrase)
    size = len(encoded())+metadata+data["worst_case_footprint_bytes"]
    for u in sorted(units,key=lambda u:(u["file"] not in changes,usage["counts"].get(u["file"],0)/u["frames"])):
        if size<data["budget_bytes"]-4096:
            break
        if u.get("storage_rate") or u.get("loop") or u["key"]>=116:
            continue
        file = u["file"]
        packed = pack(u,changes[file] if file in changes else pcm_file(source,file))
        if packed:
            v,pcm = packed
            size += v["storage_bytes"]-u["storage_bytes"]+24
            changes[file] = pcm
            u.update(v)
    order,conflicts = allocate(units,data["osc_detune"])
    if conflicts[-1]:
        raise ValueError("MIDI allocation conflicts")
    units[:] = [units[i] for i in order]
    dest.mkdir()
    (dest/"units").mkdir()
    (dest/"phrase-model.json").write_bytes(phrase)
    for name in ("prosody.json","pronunciation.dict","stress.dict"):
        shutil.copyfile(source/name,dest/name)
    for i,u in enumerate(units):
        file = u["file"]
        selector,key,velocity = sample_address(i)
        rate = u.get("storage_rate",RATE)
        if file in changes or key!=u["key"]:
            pcm = changes[file] if file in changes else pcm_file(source,file,raw=True,expected_rate=rate)
            write_sample(dest/file,pcm.tobytes(),key,rate)
        else:
            shutil.copyfile(source/file,dest/file)
        u.update(selector=selector,key=key,velocity=velocity)
    (dest/'bank.json').write_bytes(encoded())
    print(count,len(changes),conflicts,audit_bank(dest,read_voice(dest),RESERVED))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("corpus","source","usage","dest"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--count",type=int,default=100)
    parser.add_argument("--normalize",action="store_true")
    parser.add_argument("--long-words",action="store_true",help="Add longer whole-word recordings")
    parser.add_argument("--held",action="store_true")
    parser.add_argument("--vowels",action="store_true",help="Read the usage report from vowel_usage.py")
    parser.add_argument("--link-weight",type=int,default=0)
    args = parser.parse_args()
    build(args.corpus,args.source,json.loads(args.usage.read_bytes()),args.dest,args.count,args.normalize,args.link_weight,vowels=args.vowels,long_words=args.long_words,held=args.held)
