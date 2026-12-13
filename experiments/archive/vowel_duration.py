#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit compact vowel timing corrections to aligned inventory words."""

from bisect import bisect_left
from collections import defaultdict
from difflib import SequenceMatcher
import json
import math
from statistics import median

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, WORD, chunks, phone


def features(phones,durations,final):
    vowels = [i for i,p in enumerate(phones) if p[0] in VOWELS]
    for rank,i in enumerate(vowels):
        role = "s" if len(vowels)==1 else "a" if not rank else "z" if rank==len(vowels)-1 else "m"
        after = phones[i+1] if i+1<len(phones) else "#"
        coda = ("o" if after=="#" else "u" if after in ("p","t","k","s","ʃ","f","θ","tʃ")
                else "v" if after[0] in VOWELS else "c")
        edge = str(int(final))
        duration = str(min(12,round(durations[i]/(.02*RATE))))
        yield i,(edge+role,edge+role+coda,edge+role+coda+duration,
                 edge+role+coda+duration+phones[i])


def compact(data,depth=1.,limit=160,minimum=50):
    """Shrink rare log-duration corrections and retain frequent contexts."""
    groups = sorted(data["groups"].items(),key=lambda item:(-item[1][0],item[0]))
    corrections = {}
    for term,(count,value) in groups[:limit]:
        if count>=minimum:
            correction = value*count/(count+minimum)
            corrections[term] = round(depth*max(-350,min(350,correction)))
    if not corrections:
        raise ValueError("No supported vowel contexts")
    return {"vowel_duration":corrections,"duration_tracks":data["tracks"]}


def adjust(model,phones,durations,final):
    result = durations.copy()
    for i,terms in features(phones,durations,final):
        correction = next((model[k] for k in reversed(terms) if k in model),0)
        result[i] = max(1,round(durations[i]*math.exp(correction/1000)))
    return result


def observations(batch):
    from training.corpus.alignment_io import read_tier
    from experiments.archive.speech import Voice, read_voice
    from inference.frontend.lexicon import read_lexicon
    from experiments.archive.word_rhythm import adjust as rhythm

    corpus,directory,rows = batch
    bank = read_voice(directory)
    model = bank["phrase_model"]["word_rhythm"]
    voice = Voice(bank,read_lexicon(directory/"pronunciation.dict"))
    known = voice.lexicon.keys() | bank["observed_pronunciations"].keys()
    result = []

    def record(words,i,phones,mark,initial):
        duration = rhythm(model,words,i,phones,mark,initial)
        plans.append((words[i],phones,duration,i==len(words)-1))

    for row in rows:
        if any(w not in known for w in WORD.findall(chunks(row["text"]))):
            continue
        plans = []
        voice.plan(row["text"],observe_word=record)
        grid = corpus/"textgrids"/(row["id"]+".TextGrid")
        words = [(a,b,w) for a,b,w in read_tier(grid,"words") if WORD.fullmatch(w)]
        sounds = [(a,b,phone(p)) for a,b,p in read_tier(grid,"phones")]
        centres = [(a+b)/2 for a,b,_ in sounds]
        match = SequenceMatcher(None,[p[0] for p in plans],[w for _,_,w in words],autojunk=False)
        for x,y,n in match.get_matching_blocks():
            for j in range(n):
                first,last,_ = words[y+j]
                _,labels,durations,final = plans[x+j]
                data = sounds[bisect_left(centres,first):bisect_left(centres,last)]
                if [p for _,_,p in data]!=labels:
                    continue
                for i,terms in features(labels,durations,final):
                    a,b,_ = data[i]
                    ratio = (b-a)*RATE/durations[i]
                    if .25<ratio<4:
                        result.append((terms,math.log(ratio)))
    return result


def train(corpus,bank,jobs):
    from concurrent.futures import ProcessPoolExecutor
    from experiments.archive.phone_envelope import RESERVED

    rows = json.loads((corpus/"clips.json").read_bytes())
    tracks = sorted({r["track"] for r in rows})
    if not tracks or RESERVED.intersection(tracks) or any(r["role"]!="inventory" for r in rows):
        raise ValueError("Expected inventory chapters only")
    groups = defaultdict(list)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for batch in pool.map(observations,[(corpus,bank,rows[i::jobs]) for i in range(jobs)]):
            for keys,value in batch:
                for key in keys:
                    groups[key].append(value)
    if not groups:
        raise ValueError("No aligned inventory vowels")
    print(sum(len(v) for k,v in groups.items() if len(k)==2),"vowels")
    return dict(tracks=tracks,groups={k:[len(v),round(1000*median(v))] for k,v in groups.items()})


if __name__=="__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--groups",type=Path,help="Reuse a cached inventory fit")
    parser.add_argument("--depth",type=float,default=1.)
    parser.add_argument("--final-only",action="store_true")
    parser.add_argument("--placement",type=float,default=0.)
    args = parser.parse_args()
    if args.jobs<1 or args.output.exists():
        parser.error("Expected positive job count and new output file")
    if not 0<=args.depth<=2 or not 0<=args.placement<=2:
        parser.error("Use nonnegative weights up to two")
    if args.groups and args.groups.exists():
        data = json.loads(args.groups.read_bytes())
    else:
        data = train(args.corpus,args.bank,args.jobs)
        if args.groups:
            with args.groups.open("x") as stream:
                json.dump(data,stream,ensure_ascii=False)
    from experiments.archive.phone_envelope import RESERVED
    if not data["tracks"] or RESERVED.intersection(data["tracks"]):
        parser.error("Expected inventory chapters only")
    model = json.loads((args.bank/"phrase-model.json").read_bytes())
    model.update(compact(data,args.depth,145))
    if args.final_only:
        model["vowel_duration"] = {k:v for k,v in model["vowel_duration"].items()
                                   if k.startswith("1")}
    if args.placement:
        model["final_vowel_weight"] = args.placement
    else:
        model.pop("final_vowel_weight",None)
    with args.output.open("x") as stream:
        json.dump(model,stream,ensure_ascii=False,separators=(",",":"))
