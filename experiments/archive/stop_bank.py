#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Reserve alternative word-initial releases without changing ordinary diphones."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil

import numpy as np

from experiments.archive.bank import RATE, sample_bytes, write_sample
from inference.frontend.text import VOWELS, WORD, phone
from experiments.archive.book_cases import audit_bank
from experiments.archive.build_bank import BANK_RESERVE, SEARCH, Candidate, cut, edge_spectrum, level_and_pitch
from training.corpus.alignment_io import load_pcm, read_tier
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import read_voice
from experiments.archive.transition_usage import replacement_order


def collect(corpus, units, initial, word_only=False):
    sources = defaultdict(list)
    wanted = Counter()
    for unit in units:
        if count := initial.get(unit["file"]):
            labels = tuple(unit["phones"])
            wanted[labels] += count
            sources[unit["track"],unit["source_start"]].append((labels,count))
    raw = defaultdict(Counter)
    pool = defaultdict(list)
    clips = json.loads((corpus/"clips.json").read_bytes())
    if not clips or any(c["role"]!="inventory" or c["track"] in RESERVED for c in clips):
        raise ValueError("Expected inventory chapters only")
    for clip in clips:
        track = clip["track"]
        origin = round(clip["offset_seconds"]*RATE)
        path = corpus/"textgrids"/(clip["id"]+".TextGrid")
        starts = {origin+round(t*RATE) for t,_,w in read_tier(path,"words")
                  if WORD.fullmatch(w)} if word_only else None
        phones = [(origin+round(a*RATE),origin+round(b*RATE),p,phone(p))
                  for a,b,p in read_tier(path,"phones")]
        for i,(a,b,p,label) in enumerate(phones):
            for key,count in sources.get((track,(a+b)//2),()):
                if label==key[0]:
                    raw[key][p] += count
            if starts is not None and a not in starts:
                continue
            if "ʰ" not in p or not .060*RATE <= b-a <= .160*RATE:
                continue
            for n in range(2,min(7,len(phones)-i)+1):
                seq = phones[i:i+n]
                key = tuple(item[3] for item in seq)
                if key not in wanted:
                    continue
                centres = tuple((left+right)//2 for left,right,_,_ in seq)
                pool[key].append((track,a,b,centres[1:],seq[-1][1],clip["anchor_coverage"]))
    return wanted,raw,pool


def release_candidate(key, choices, corpus, cache, typical, match_noise=False):
    """Place the leading fade in the closure before the release burst."""
    def score(item):
        track,a,b,centres,end,coverage = item
        onset = a+round(.020*RATE)
        return abs(centres[-1]-onset-typical)/(.050*RATE)+.4*(track>=100)+3*(1-coverage)

    from scipy.signal import butter, sosfilt
    from experiments.archive.measure_stops import activity

    sos = butter(4,2300,fs=RATE,btype="highpass",output="sos")
    results = []
    noise = []
    for item in sorted(choices,key=score)[:40]:
        track,a,b,centres,end,_ = item
        x = load_pcm(corpus/"decoded",track,cache)
        half = round(.003*RATE)
        starts = np.arange(a+round(.008*RATE),min(a+round(.040*RATE),b-round(.040*RATE)),44)
        if not len(starts):
            continue
        energy = np.mean(x[starts[:,None]+np.arange(-half,half)].astype(float)**2,axis=1)
        penalty = np.abs(starts-a-.020*RATE)/(.015*RATE)
        j = np.argmin(10*np.log10(1+energy)+penalty)
        start = int(starts[j])
        quiet = 10*np.log10(1+energy[j])-20*np.log10(32768)
        if quiet > -39:
            continue
        anchors = tuple(t-start for t in centres[:-1])
        stop = centres[-1]
        if stop-start<.050*RATE:
            continue
        entry = Candidate(key,track,start,stop,max(a,start-SEARCH),min(end,stop+SEARCH),0,anchors)
        db,hz = level_and_pitch(x,centres[0])
        if not 145<hz<310 or db < -36:
            continue
        # Use a well-exposed vowel and a release with energy above closure noise.
        release = x[start+half:b].astype(float)
        level = 10*np.log10(1+np.mean(release**2))-20*np.log10(32768)
        if level-quiet<9:
            continue
        cost = score(item)+abs(hz-215)/45+abs(db+22)/9+abs(level-db+13)/14
        if match_noise:
            # Keep the air component of the recorded release. Estimate the
            # target on the complete source phones, before choosing the cut.
            vowel_end = 2*centres[0]-b
            segment = x[a:vowel_end]
            high = sosfilt(sos,segment)
            span = (b-a)/RATE,len(segment)/RATE
            noise.append(activity(segment,high,0.,*span))
            retained = activity(segment,high,(start-a)/RATE,*span)
        else:
            retained = 0
        results.append((cost,entry,retained))
    target = np.median(noise) if noise else 0
    results = [(cost+abs(retained-target)/12,entry) for cost,entry,retained in results]
    for _,entry in sorted(results,key=lambda pair:pair[0]):
        x = cache[entry.track]
        result = cut(x,entry)
        if result is None:
            continue
        pcm,start,stop = result
        left,pitch_left = level_and_pitch(x,entry.start)
        right,pitch_right = level_and_pitch(x,entry.stop)
        unit = dict(phones=list(key),aspirated=True,frames=len(pcm),start=start,stop=stop,
                    track=entry.track,source_start=entry.start,source_stop=entry.stop,
                    pitch_start=pitch_left,pitch_end=pitch_right,level_start=left,level_end=right,
                    band_start=edge_spectrum(x,entry.start),band_end=edge_spectrum(x,entry.stop),
                    storage_bytes=sample_bytes(len(pcm)))
        if entry.anchors:
            unit.update(anchors=list(entry.anchors),pitch_anchors=[
                round(level_and_pitch(x,entry.start+t)[1]) if label[0] in VOWELS else 0
                for t,label in zip(entry.anchors,key[1:-1],strict=True)])
        return unit,pcm
    return None


def build(corpus,source,usage,dest,limit,all_stops=False,word_only=False):
    audit_bank(source,read_voice(source),RESERVED)
    bank = json.loads((source/'bank.json').read_bytes())
    units = bank["units"]
    if any(u.get("aspirated") for u in units):
        raise ValueError("Expected a bank without alternate releases")
    counts = usage["counts"]
    available = [i for i in replacement_order(units,counts) if not counts.get(units[i]["file"])]
    wanted,raw,pool = collect(corpus,units,usage["initial"],word_only)
    priority = Counter({k:sum(n for p,n in v.items() if "ʰ" not in p) for k,v in raw.items()})
    if all_stops:
        priority.update(wanted)
    cache,changes = {},{}
    print("Training attacks",sum(wanted.values()),"located",sum(sum(v.values()) for v in raw.values()),
          "unaspirated",sum(n for v in raw.values() for p,n in v.items() if "ʰ" not in p))
    for key,weight in priority.most_common():
        if not available or len(changes)>=limit or not weight:
            break
        lengths = [u["stop"]-u["start"] for u in units if tuple(u["phones"])==key]
        if not lengths:
            continue
        result = release_candidate(key,pool[key],corpus,cache,np.median(lengths),word_only)
        if result is None:
            continue
        unit,pcm = result
        # Exclude addresses that can overlap another occurrence of the same key.
        conflicts = {u["key"] for u in units if u["phones"][-1]==key[0] or u["phones"][0]==key[-1]}
        slot = next((i for i in available if units[i]["key"] not in conflicts),None)
        if slot is None:
            continue
        available.remove(slot)
        old = units[slot]
        unit.update({k:old[k] for k in ("file","key","velocity","selector")})
        units[slot] = unit
        changes[unit["file"]] = pcm
        print("".join(key),weight,unit["file"],unit["track"])
    if not changes:
        raise ValueError("No usable release variants")
    bank["pcm_bytes"] = sum(2*u["frames"]*u.get("storage_rate",RATE)//RATE for u in units)
    bank["sample_page_bytes"] = sum(u["storage_bytes"] for u in units)
    bank["worst_case_footprint_bytes"] = BANK_RESERVE+bank["sample_page_bytes"]
    dest.mkdir(parents=True)
    (dest/"units").mkdir()
    for name in ("phrase-model.json","prosody.json","pronunciation.dict","stress.dict"):
        if (source/name).exists():
            (dest/name).symlink_to((source/name).resolve())
    for u in units:
        file = u["file"]
        if file in changes:
            write_sample(dest/file,changes[file].tobytes(),u["key"])
        else:
            shutil.copyfile(source/file,dest/file)
    (dest/'bank.json').write_text(json.dumps(bank,ensure_ascii=False,separators=(",",":")))
    print(len(changes),audit_bank(dest,read_voice(dest),RESERVED))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("corpus","source","usage","dest"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--limit",type=int,default=24)
    parser.add_argument("--all-stops",action="store_true")
    parser.add_argument("--word-only",action="store_true")
    args = parser.parse_args()
    build(args.corpus,args.source,json.loads(args.usage.read_bytes()),args.dest,args.limit,args.all_stops,args.word_only)
