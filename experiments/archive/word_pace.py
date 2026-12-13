#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Predict the remaining word duration error in milliseconds before sample selection."""

from difflib import SequenceMatcher
import json
import math

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, WORD, chunks


def features(table, words, i, phones, mark, durations):
    from experiments.archive.speech import word_position

    def frequency(word):
        return math.log1p(table.get(word, {}).get("any", (0,0,0))[2])/8

    count = len(words)
    word = words[i]
    entry = table.get(word, {})
    profile = entry.get(word_position(i,count))
    time = sum(durations)*10/RATE
    vowels = sum(p[0] in VOWELS for p in phones)
    vowel_time = sum(d for p,d in zip(phones,durations,strict=True) if p[0] in VOWELS)
    core = (1,time,max(time-3,0),max(time-5,0),len(phones),vowels,
            len(word),vowel_time*10/RATE,frequency(word),int(bool(entry)),
            int(bool(profile)),math.log1p(profile[2])/6 if profile else 0,
            time*frequency(word),time*int(bool(profile)),int(phones[-1][0] in VOWELS))
    context = []
    for j in (i-1,i+1):
        if 0<=j<count:
            context.extend((1,len(words[j]),frequency(words[j]),int(word==words[j])))
        else:
            context.extend((0,0,0,0))
    result = [*core,*context,int(mark==","),min(count,12)/12]
    for active in (i==0,i==count-2,i==count-1):
        result.extend(v if active else 0 for v in core)
    return result


def adjust(weights, table, words, i, phones, mark, durations):
    values = features(table,words,i,phones,mark,durations)
    delta = sum(a*b for a,b in zip(weights,values,strict=True))/10
    scale = 1+max(-.24,min(.24,delta*RATE/(1000*sum(durations))))
    return [max(1,round(d*scale)) for d in durations]


def observations(batch):
    from training.corpus.alignment_io import read_tier
    from experiments.archive.speech import Voice, read_voice
    from inference.frontend.lexicon import read_lexicon

    corpus,directory,rows = batch
    bank = read_voice(directory)
    bank["phrase_model"].pop("word_pace",None)
    voice = Voice(bank,read_lexicon(directory/"pronunciation.dict"))
    known = voice.lexicon.keys() | bank["observed_pronunciations"].keys()
    result = []

    def record(words,i,phones,mark,durations):
        values = features(bank["prosody"]["words"],words,i,phones,mark,durations)
        plans.append((words[i],values,sum(durations)*1000/RATE))

    for row in rows:
        if any(w not in known for w in WORD.findall(chunks(row["text"]))):
            continue
        plans = []
        voice.plan(row["text"],observe_pace=record)
        grid = corpus/"textgrids"/(row["id"]+".TextGrid")
        aligned = [(w,(b-a)*1000) for a,b,w in read_tier(grid,"words") if WORD.fullmatch(w)]
        match = SequenceMatcher(None,[p[0] for p in plans],[a[0] for a in aligned],autojunk=False)
        for a,b,n in match.get_matching_blocks():
            for j in range(n):
                _,values,target = plans[a+j]
                actual = aligned[b+j][1]
                if .36*target<actual<2.9*target:
                    result.append((values,actual-target))
    return result


def fit(rows):
    import numpy as np

    if not rows:
        raise ValueError("No aligned words")
    x = np.asarray([v for v,_ in rows],float)
    y = np.asarray([d for _,d in rows])
    residual = y
    for _ in range(8):
        w = 1/np.maximum(1,abs(residual)/30)
        xt = x.T*w
        beta = np.linalg.solve(xt@x+20*np.eye(x.shape[1]),xt@y)
        residual = y-x@beta
    return np.rint(beta*10).astype(int).tolist()


def train(corpus,directory,jobs):
    from concurrent.futures import ProcessPoolExecutor
    from experiments.archive.phone_envelope import RESERVED

    rows = json.loads((corpus/"clips.json").read_bytes())
    if not rows or any(r["role"]!="inventory" or r["track"] in RESERVED for r in rows):
        raise ValueError("Expected only inventory chapters")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        batches = [(corpus,directory,rows[i::jobs]) for i in range(jobs)]
        pairs = [pair for batch in pool.map(observations,batches) for pair in batch]
    print(len(pairs),"aligned inventory words")
    return dict(word_pace=fit(pairs),pace_tracks=sorted({row["track"] for row in rows}))


if __name__=="__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--jobs",type=int,default=4)
    args = parser.parse_args()
    if args.jobs<1 or args.output.exists():
        parser.error("Expected positive job count and new output file")
    model = json.loads((args.bank/"phrase-model.json").read_bytes())
    model.update(train(args.corpus,args.bank,args.jobs))
    with args.output.open("x") as stream:
        json.dump(model,stream,ensure_ascii=False,separators=(",",":"))
