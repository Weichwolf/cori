#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Calibrate the time assigned to the last word and the following comma gap."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, WORD
from training.corpus.corpus_split import EXCLUDED
from inference.models.reading_pause import predict


def inventory(corpus):
    rows = json.loads((corpus/"clips.json").read_bytes())
    if not rows or any(c["role"]!="inventory" or c["track"] in EXCLUDED for c in rows):
        raise ValueError("Expected only inventory chapters")
    selected = [c for c in rows if 0<c["track"]<100]
    if not selected:
        raise ValueError("Expected Frankenstein inventory chapters")
    return selected


def collect(batch):
    from training.corpus.alignment_io import read_tier
    from experiments.archive.speech import Voice, read_voice, chunks
    from inference.frontend.lexicon import read_lexicon, phrase_parts
    from experiments.archive.word_clock import intervals

    corpus,directory,rows = batch
    bank = read_voice(directory)
    model = bank["phrase_model"]
    voice = Voice(bank,read_lexicon(directory/"pronunciation.dict"))
    known = voice.lexicon.keys() | bank["observed_pronunciations"].keys()
    result = []
    for clip in rows:
        text = clip["text"]
        if "," not in text or any(w not in known for w in WORD.findall(chunks(text))):
            continue
        parts = phrase_parts(text,model.get("linked_commas",()),model.get("trailing_commas",()))
        offset = 0
        commas = {}
        for j,part in enumerate(parts):
            words = WORD.findall(part)
            offset += len(words)
            if words and j+1<len(parts) and parts[j+1]==",":
                commas[offset] = words
        if not commas:
            continue
        path = corpus/"textgrids"/(clip["id"]+".TextGrid")
        ref = [(w,a,b) for a,b,w in read_tier(path,"words") if WORD.fullmatch(w)]
        if [w for w,_,_ in ref]!=[w for part in parts for w in WORD.findall(part)]:
            continue
        requests = []
        def capture(words,i,phones,mark,lengths):
            requests.append((words,i,phones,mark,lengths))
        score = voice.plan(text,observe_target=capture)
        actual = list(intervals(score["events"]))
        if len(actual)!=len(ref) or len(requests)!=len(ref):
            continue
        for k,seq in commas.items():
            if k>=len(ref):
                continue
            words,i,phones,mark,lengths = requests[k-1]
            if words!=seq or i!=len(words)-1 or mark!=",":
                continue
            after = ref[k][0]
            gap = predict(model["reading_pause"],mark,words,after,None)
            duration = round(1000*(ref[k-1][2]-ref[k-1][1]))
            silence = round(1000*(ref[k][1]-ref[k-1][2]))
            a,b,_ = actual[k-1]
            if 25<=duration<=1300 and 0<=silence<=1500 and gap is not None:
                result.append([clip["track"],words,after,phones,lengths,gap,
                               duration,silence,round((b-a)*1000/RATE)])
    return result


def observations(corpus,bank,jobs):
    from experiments.archive.book_cases import audit_bank
    from experiments.archive.speech import read_voice
    base = read_voice(bank)
    audit_bank(bank,base,EXCLUDED)
    model = base.get("phrase_model",{})
    if (not model.get("word_clock") or "boundary_time" in model
            or "," not in model.get("reading_pause",{}).get("weights",{})):
        raise ValueError("Expected an uncalibrated word clock")
    rows = inventory(corpus)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return [r for batch in pool.map(collect,[(corpus,bank,rows[i::jobs]) for i in range(jobs)]) for r in batch]


def features(words,after,phones,lengths,gap):
    from inference.frontend.lexical_features import lexical

    vowels = [p for p in phones if p[0] in VOWELS]
    voiced = sum(d for p,d in zip(phones,lengths,strict=True) if p[0] in VOWELS)
    end = phones[-1][0]
    core = [1.,sum(lengths)/(.4*RATE),voiced/(.2*RATE),lengths[-1]/(.1*RATE),
            len(phones)/4,len(vowels)/2,len(vowels)==1,min(len(words),12)/6,
            len(words)==1,len(words)<=3,gap/350,end in VOWELS,end in "ptkbdɡ",
            end in "szʃʒθðfv",end in "mnŋɹl",after=="and",after=="but"]
    return [*core,*lexical(words[-1]),*lexical(after)]


def fit(rows,*,include_gap=False):
    if not rows or any(not 0<r[0]<100 or r[0] in EXCLUDED for r in rows):
        raise ValueError("Expected Frankenstein inventory observations")
    x = np.asarray([features(*r[1:6]) for r in rows])
    planned = np.array([sum(r[4])*1000/RATE for r in rows])
    actual,gaps,stored = np.asarray([r[6:] for r in rows]).T
    predictions = [planned,stored,np.asarray([r[5] for r in rows])]
    weights = []
    for base,truth in zip(predictions,[actual,actual,gaps],strict=True):
        y = truth-base
        error = y-np.median(y)
        penalty = np.full(x.shape[1],18.)
        penalty[0] = .01
        for _ in range(12):
            w = 60/np.maximum(60,abs(error))
            beta = np.linalg.solve((x.T*w)@x+np.diag(penalty),x.T@(w*y))
            error = y-x@beta
        weights.append(np.rint(beta*10).astype(int).tolist())
    return dict(tracks=sorted({r[0] for r in rows}),weights=weights if include_gap else weights[:2])


def corrections(model,words,after,phones,lengths,gap):
    x = features(words,after,phones,lengths,gap)
    return [sum(a*b for a,b in zip(x,w,strict=True))/10 for w in model["weights"]]


def adjust(model,words,after,phones,lengths,gap):
    target,stored = corrections(model,words,after,phones,lengths,gap)
    blend = model.get("source_share",0.)
    if not 0<=blend<=1:
        raise ValueError("Invalid sample clock share")
    delta = (1-blend)*target+blend*stored
    ms = max(-35,min(105,delta))
    scale = 1+max(-.15,min(.36,ms*RATE/(1000*sum(lengths))))
    return [max(1,round(d*scale)) for d in lengths]


def limit_repeats(sequence,first,ms):
    """Bound looped source time on nuclei in the last word of a clause."""
    from inference.frontend.text import SILENCE
    from experiments.archive.vowel_loop import LEAD

    if not 0<=ms<=150:
        raise ValueError("Invalid repeat allowance")
    result = []
    offset = 0
    for u,fallback in sequence:
        if u.get("nucleus"):
            if offset>=first and "loop" in u:
                end = u["loop"][1]+LEAD+round(ms*.001*RATE)
                trim = max(0,u["stop"]-end)
                u = dict(u,stop=u["stop"]-trim,frames=u["frames"]-trim,max_gate=end-LEAD)
        elif fallback:
            offset += int(u["phones"][0]==SILENCE)
        else:
            offset += len(u["phones"])-1
        result.append((u,fallback))
    return result


def validate(rows):
    changes = []
    for fold in range(5):
        model = fit([r for r in rows if r[0]%5!=fold],include_gap=True)
        for row in rows:
            if row[0]%5!=fold:
                continue
            _,_,_,_,lengths,gap,actual,silence,stored = row
            a,b,c = corrections(model,*row[1:6])
            plan = sum(lengths)*1000/RATE
            changes.append([plan-actual,plan+a-actual,stored-actual,stored+b-actual,
                            gap-silence,gap+c-silence])
    values = np.array(changes)
    print("Plan, stored and gap errors before and after the linear fit")
    print("MAE",abs(values).mean(0).round(2),"median",np.median(values,axis=0).round(2))
    print("Residual correlation",round(float(np.corrcoef(values[:,2],values[:,4])[0,1]),3))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","bank","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--jobs",type=int,default=5)
    args = cli.parse_args()
    if args.jobs<1 or args.output.exists():
        cli.error("Expected positive job count and new output")
    rows = observations(args.corpus,args.bank,args.jobs)
    print(len(rows),"commas")
    validate(rows)
    with args.output.open("x") as f:
        json.dump(dict(boundary_time=fit(rows)),f,separators=(",",":"))
