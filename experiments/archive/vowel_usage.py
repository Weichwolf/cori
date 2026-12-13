#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Rank requests to replace a split vowel and its neighbours with a single take."""

import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from inference.frontend.text import SILENCE, VOWELS, WORD, chunks
from experiments.archive.expressive_midi import Expression
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import Voice, read_voice
from inference.frontend.lexicon import read_lexicon


def requests(sequence):
    """Collapse the two flanks of a vowel, including any inserted nucleus."""
    for i,(left,fallback) in enumerate(sequence[:-1]):
        if fallback or left.get("nucleus") or left["phones"][-1][0] not in VOWELS:
            continue
        right,bridge = sequence[i+1]
        held = right.get("nucleus",False)
        if held:
            if i+2>=len(sequence):
                continue
            right,bridge = sequence[i+2]
        if bridge or right["phones"][0]!=left["phones"][-1]:
            continue
        if not held and left["track"]==right["track"] and left["source_stop"]==right["source_start"]:
            continue
        key = tuple(left["phones"]+right["phones"][1:])
        if SILENCE in key[1:-1] or len(key)>7:
            continue
        yield key,held


def observe(batch):
    source,rows = batch
    bank = read_voice(source)
    voice = Voice(bank,read_lexicon(source/"pronunciation.dict"))
    counts,summary = Counter(),Counter()
    demands = defaultdict(list)

    class Survey(Expression):
        def lengthen(self,sequence,phones,durations,words,goals=None):
            selected = super().lengthen(sequence,phones,durations,words,goals)
            counts.update(u["file"] for u,_ in selected)
            for key,held in requests(selected):
                summary["splices"] += 1+int(held)
                if key in voice.inventory:
                    continue
                demands[key].append(int(held))
            return selected

    voice.expression = Survey(bank,source)
    known = voice.lexicon.keys() | bank["observed_pronunciations"].keys()
    for row in rows:
        if all(w in known for w in WORD.findall(chunks(row["text"]))):
            voice.plan(row["text"])
            summary["texts"] += 1
    return counts,summary,{key:(len(flags),sum(flags)) for key,flags in demands.items()}


def candidates(corpus,usage):
    """Find complete recordings of frequent split vowels in training chapters."""
    from experiments.archive.bank import CLAUSE_EDGE_SECONDS, RATE
    from inference.frontend.text import phone
    from experiments.archive.build_bank import Candidate, SEARCH
    from training.corpus.alignment_io import read_tier

    rows = json.loads((corpus/"clips.json").read_bytes())
    if (not rows or any(r["role"]!="inventory" or r["track"] in RESERVED for r in rows)
            or set(usage["tracks"])!={r["track"] for r in rows}):
        raise ValueError("Expected matching inventory chapters only")
    wanted = {tuple(k):(n,h) for k,n,h in usage["missing"] if n+h>=20}
    groups = defaultdict(list)
    edge = round(CLAUSE_EDGE_SECONDS*RATE)
    for row in rows:
        origin = round(row["offset_seconds"]*RATE)
        grid = corpus/"textgrids"/(row["id"]+".TextGrid")
        spans = [(origin+round(a*RATE),origin+round(b*RATE),phone(p)) for a,b,p in read_tier(grid,"phones")]
        labels = tuple(p for _,_,p in spans)
        for i,(a,b,p) in enumerate(spans):
            for j in range(i+2,min(i+7,len(labels))):
                key = labels[i:j+1]
                if key not in wanted:
                    continue
                c,d,q = spans[j]
                start = max(a,b-edge) if p==SILENCE else (a+b)//2
                end = min(d,c+edge) if q==SILENCE else (c+d)//2
                if min(start-a,d-end)<.004*RATE or not .065*RATE<end-start<.65*RATE:
                    continue
                anchors = tuple((l+r)//2-start for l,r,_ in spans[i+1:j])
                groups[key].append(Candidate(key,row["track"],start,end,max(start-SEARCH,a),
                    min(end+SEARCH,d),1-row["anchor_coverage"],anchors))
    for key in sorted(groups,key=lambda k:(-sum(wanted[k]),k)):
        if len(groups[key])>=3:
            count,held = wanted[key]
            # Seek longer examples when the current bank usually inserts a nucleus.
            yield key,groups[key],.5+.3*held/count


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("corpus","source","output"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--jobs",type=int,default=3)
    args = parser.parse_args()
    rows = json.loads((args.corpus/"clips.json").read_bytes())
    if not rows or any(r["role"]!="inventory" or r["track"] in RESERVED for r in rows):
        parser.error("Expected inventory texts only")
    counts,summary,requests_total,holds = Counter(),Counter(),Counter(),Counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for usage,stats,pairs in pool.map(observe,[(args.source,rows[i::args.jobs]) for i in range(args.jobs)]):
            summary.update(stats)
            counts.update(usage)
            for key,(n,held) in pairs.items():
                requests_total[key] += n
                holds[key] += held
    missing = [(key,requests_total[key],holds[key]) for key in sorted(requests_total)]
    print(summary,requests_total.most_common(8))
    with args.output.open("x") as stream:
        json.dump(dict(summary=summary,counts=counts,missing=missing,
                       tracks=sorted({r["track"] for r in rows})),stream,ensure_ascii=False)
