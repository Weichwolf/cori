#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure realized hold lengths from inventory text for intact syllable selection."""

import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from inference.frontend.text import SILENCE, WORD, chunks
from experiments.archive.expressive_midi import Expression
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import Voice, read_voice
from inference.frontend.lexicon import read_lexicon


def holds(sequence):
    for j in range(1,len(sequence)-1):
        left,nucleus,right = sequence[j-1:j+2]
        if not nucleus[0].get("loop") or any(f for _,f in (left,nucleus,right)):
            continue
        a,b,c = left[0],nucleus[0],right[0]
        if (len(a["phones"])!=2 or len(c["phones"])!=2 or a.get("nucleus") or c.get("nucleus")
                or a["phones"][-1]!=c["phones"][0] or a["phones"][-1]!=b["phones"][0]):
            continue
        key = tuple(a["phones"]+c["phones"][1:])
        if SILENCE not in key:
            yield j,key,sum(u["stop"]-u["start"] for u in (a,b,c))


def survey(batch):
    directory,rows = batch
    bank = read_voice(directory)
    voice = Voice(bank,read_lexicon(directory/"pronunciation.dict"))
    counts = Counter()
    durations = defaultdict(list)

    class Collector(Expression):
        def lengthen(self,*args):
            selected = super().lengthen(*args)
            counts.update(u["file"] for u,_ in selected)
            for _,key,length in holds(selected):
                durations[key].append(length)
            return selected

    voice.expression = Collector(bank,directory)
    known = voice.lexicon.keys() | bank["observed_pronunciations"].keys()
    texts = 0
    for row in rows:
        if all(w in known for w in WORD.findall(chunks(row["text"]))):
            voice.plan(row["text"])
            texts += 1
    return texts,counts,durations


def gather(corpus,directory,jobs):
    rows = json.loads((corpus/"clips.json").read_bytes())
    if not rows or any(r["role"]!="inventory" or r["track"] in RESERVED for r in rows):
        raise ValueError("Expected inventory only")
    counts = Counter()
    durations = defaultdict(list)
    texts = 0
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for n,usage,groups in pool.map(survey,[(directory,rows[i::jobs]) for i in range(jobs)]):
            texts += n
            counts.update(usage)
            for key,values in groups.items():
                durations[key].extend(values)
    print(texts,"texts",sum(map(len,durations.values())),"holds",len(durations),"types")
    return dict(tracks=sorted({r["track"] for r in rows}),counts=counts,
                durations=sorted(durations.items()))


def candidates(corpus,usage):
    """Rank one-word triphones by the number of requested lengths they fit."""
    import numpy as np
    from experiments.archive.bank import RATE
    from inference.frontend.text import phone
    from experiments.archive.build_bank import Candidate, SEARCH
    from training.corpus.alignment_io import read_tier

    rows = json.loads((corpus/"clips.json").read_bytes())
    if (not rows or any(r["role"]!="inventory" or r["track"] in RESERVED for r in rows)
            or set(usage["tracks"])!={r["track"] for r in rows}):
        raise ValueError("Expected matching inventory chapters only")
    wanted = {tuple(k):np.asarray(v) for k,v in usage["durations"] if len(v)>=10}
    pool = defaultdict(list)
    for row in rows:
        grid = corpus/"textgrids"/(row["id"]+".TextGrid")
        origin = round(row["offset_seconds"]*RATE)
        starts = {round(a*RATE) for a,b,w in read_tier(grid,"words") if WORD.fullmatch(w)}
        spans = [(round(a*RATE),round(b*RATE),phone(p)) for a,b,p in read_tier(grid,"phones")]
        for left,middle,right in zip(spans,spans[1:],spans[2:]):
            key = left[2],middle[2],right[2]
            if key not in wanted or middle[0] in starts or right[0] in starts:
                continue
            a,b,c = [(x+y)//2 for x,y,_ in (left,middle,right)]
            if min(a-left[0],right[1]-c)<.004*RATE or not .1*RATE<c-a<.5*RATE:
                continue
            fits = np.maximum(0,1-abs(wanted[key]-(c-a))/(.055*RATE)).sum()
            if fits<3:
                continue
            take = Candidate(key,row["track"],origin+a,origin+c,origin+max(a-SEARCH,left[0]),
                             origin+min(c+SEARCH,right[1]),1-row["anchor_coverage"],(b-a,))
            pool[key].append((fits,take))
    for key in sorted(pool,key=lambda k:(-max(f for f,_ in pool[k]),k)):
        best = max(f for f,_ in pool[key])
        yield key,[e for f,e in pool[key] if f>=.8*best],.5


def collapse(sequence,words,inventory,limit_ms):
    """Use a whole recorded syllable only after timing has requested a hold."""
    from experiments.archive.bank import RATE
    if not 0<limit_ms<=100:
        raise ValueError("Expected a positive duration tolerance up to 100 ms")
    boundaries = {last for _,last,_ in words}
    offsets = []
    index = 0
    for unit,fallback in sequence:
        offsets.append(index)
        if fallback:
            index += int(unit["phones"][0]==SILENCE)
        elif not unit.get("nucleus"):
            index += len(unit["phones"])-1
    result = []
    cursor = 0
    for j,key,length in holds(sequence):
        first = offsets[j-1]
        if j-1<cursor or first in boundaries or first+1 in boundaries:
            continue
        candidates = inventory.get(key,())
        if not candidates:
            continue
        def error(u):
            return abs(u["stop"]-u["start"]-length)
        winner = min(candidates,key=error)
        if error(winner)>limit_ms*.001*RATE:
            continue
        result.extend(sequence[cursor:j-1])
        result.append((winner,False))
        cursor = j+2
    return result+sequence[cursor:]


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("corpus","bank","output"):
        cli.add_argument(arg,type=Path)
    cli.add_argument("--jobs",type=int,default=3)
    args = cli.parse_args()
    stats = gather(args.corpus,args.bank,args.jobs)
    with args.output.open("x") as stream:
        json.dump(stats,stream,ensure_ascii=False)
