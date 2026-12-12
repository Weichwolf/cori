#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare text-planned word pitch with its realization and the audiobook."""

import argparse
from pathlib import Path

import numpy as np

from measure_phrase_register import readings
from speech import Voice,prepare_lexicon,read_voice


def compare(bank,runs):
    data = [readings(run) for run in runs]
    labels = sorted((runs[0]/"synth/cori").glob("*.lab"))
    texts = {f.name.split("--")[0]:f.read_text() for f in labels}
    lex = prepare_lexicon("\n".join(texts.values()),bank/"pronunciation.dict","english_uk_mfa")
    voice = Voice(read_voice(bank),lex)
    records = []
    for case,text in texts.items():
        plans = []
        def capture(words,mark,phones,ranges,lengths,targets):
            plans.extend((w,hz,i,len(words)) for i,(w,hz) in enumerate(targets))
        voice.plan(text,observe_clause=capture)
        for j,(word,hz,i,n) in enumerate(plans):
            key = case,j
            if not all(key in run for run in data):
                continue
            rows = [run[key] for run in data]
            if any(row["word"]!=word for row in rows):
                raise ValueError("Text and comparison labels disagree")
            values = [rows[0]["original_pitch_hz"],hz,*(r["generated_pitch_hz"] for r in rows)]
            if all(values):
                records.append([i,n,*list(1200*np.log2(np.asarray(values,float)/214))])
    values = np.asarray(records)
    pos,length,ref,plan = values[:,:4].T
    for name,mask in (("all",length>0),("first",pos==0),("last",pos==length-1),
                      ("interior",(pos>0)&(pos<length-1)),("low",plan<-150),("high",plan>150)):
        if not mask.any():
            continue
        pitches = values[mask,2:]
        print(name,len(pitches),"mean cents",pitches.mean(axis=0).round(1),
              "sd",pitches.std(axis=0).round(1),"MAE to book",
              abs(pitches[:,1:]-pitches[:,:1]).mean(axis=0).round(1),
              "MAE to plan",abs(pitches[:,2:]-pitches[:,1:2]).mean(axis=0).round(1))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank",type=Path)
    cli.add_argument("runs",type=Path,nargs="+")
    args = cli.parse_args()
    compare(args.bank,args.runs)
