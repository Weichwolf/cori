#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit shared sample durations to inventory word residuals on the text planner clock."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr

from experiments.archive.bank import RATE
from inference.frontend.text import WORD, chunks
from experiments.archive.book_cases import audit_bank
from training.corpus.alignment_io import read_tier
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.speech import Voice, read_voice
from inference.frontend.lexicon import read_lexicon
from experiments.archive.word_clock import intervals


def contributions(events):
    """Attribute overlapping word fragments to the samples that supply them."""
    cursor = 0
    for a,b,goal in intervals(events):
        while cursor<len(events) and events[cursor]["at"]+events[cursor]["stop"]<=a:
            cursor += 1
        terms = []
        for index in range(cursor,len(events)):
            e = events[index]
            start = e["at"]+e["centre"]
            if start>=b:
                break
            if e.get("loop") or e.get("inhale"):
                continue
            count = min(b,e["at"]+e["stop"])-max(a,start)
            if count>0:
                terms.append((e["file"],count))
        yield b-a,goal,terms


def collect(batch):
    root,directory,rows = batch
    bank = read_voice(directory)
    voice = Voice(bank,read_lexicon(directory/"pronunciation.dict"))
    known = voice.lexicon.keys() | bank["observed_pronunciations"].keys()
    result = []
    for row in rows:
        if not set(WORD.findall(chunks(row["text"])))<=known:
            continue
        score = voice.plan(row["text"])
        tokens = [w for c in score["clauses"] for w in c["words"]]
        spans = list(contributions(score["events"]))
        if len(spans)!=len(tokens):
            raise ValueError("Missing word timing markers")
        aligned = [(a,b,w) for a,b,w in read_tier(root/"textgrids"/(row["id"]+".TextGrid"),"words")
                   if WORD.fullmatch(w)]
        matcher = SequenceMatcher(None,tokens,[w for _,_,w in aligned],autojunk=False)
        for i,j,n in matcher.get_matching_blocks():
            for k in range(n):
                measured,goal,terms = spans[i+k]
                a,b,_ = aligned[j+k]
                actual = round((b-a)*RATE)
                if terms and .4<actual/goal<2.5:
                    result.append((row["track"],measured,goal,actual,terms))
    return result


def fit(x,y):
    """Iteratively reweighted least squares with a 45 ms robust loss transition."""
    error = y
    for _ in range(5):
        weight = np.sqrt(45/np.maximum(45,abs(error)))
        gain = lsqr(x.multiply(weight[:,None]),y*weight,damp=425,atol=1e-6,btol=1e-6)[0]
        gain = np.clip(gain,-.17,.25)
        error = y-x@gain
    return gain


def train(root,directory,jobs):
    bank = read_voice(directory)
    audit_bank(directory,bank,EXCLUDED)
    rows = json.loads((root/"clips.json").read_bytes())
    if not rows or any(r["track"] in EXCLUDED or r["role"]!="inventory" for r in rows):
        raise ValueError("Expected isolated inventory")
    ids = {u["file"]:i for i,u in enumerate(bank["units"])}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        batches = [(root,directory,rows[i::jobs]) for i in range(jobs)]
        data = [r for group in pool.map(collect,batches) for r in group]
    columns,values,offsets = [],[],[0]
    for *_,terms in data:
        for name,frames in terms:
            columns.append(ids[name])
            values.append(frames*1000/RATE)
        offsets.append(len(columns))
    x = csr_matrix((values,columns,offsets),shape=(len(data),len(ids)))
    tracks,measured,goal,actual = np.array([r[:4] for r in data]).T
    y = (.7*actual+.3*goal-measured)*1000/RATE
    test = tracks%5==0
    if not test.any() or test.all():
        raise ValueError("Missing inventory folds")
    estimated = fit(x[~test],y[~test])
    error = (actual[test]-measured[test])*1000/RATE
    print(len(data),"words,",len(error),"validation, mean absolute ms",
          abs(error).mean(),abs(error-x[test]@estimated).mean(),flush=True)
    gain = fit(x,y)
    return dict(tracks=sorted(set(tracks.tolist())),gains={name:round(1000*gain[i])
                for name,i in ids.items() if abs(gain[i])>.005})


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus","bank","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--jobs",type=int,default=4)
    args = cli.parse_args()
    result = train(args.corpus,args.bank,args.jobs)
    with args.output.open("x") as out:
        json.dump(result,out,separators=(",",":"))
