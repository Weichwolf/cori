#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare text-planned word pitch with its realization and the audiobook."""

import argparse
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from experiments.archive.measure_phrase_register import readings
from experiments.archive.bank import RATE
from experiments.archive.fit_pcm import inventory
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, Voice, prepare_lexicon, read_voice
from inference.frontend.lexicon import read_lexicon


def inventory_positions(planned,labels):
    """Recover common word indices after forced alignment skips a token."""
    pairs = SequenceMatcher(None,planned,labels,autojunk=False)
    return {i+k:j+k for i,j,n in pairs.get_matching_blocks() for k in range(n)}


def compare(bank,runs):
    calibration = (runs[0]/"inventory.json").exists()
    if calibration:
        texts = {r["id"]:r["text"] for r in inventory(runs[0])}
        if any({r["id"]:r["text"] for r in inventory(run)}!=texts for run in runs[1:]):
            raise ValueError("Mismatched inventory readings")
        data = [readings(run/"clean") for run in runs]
        lex = read_lexicon(bank/"pronunciation.dict")
        path = lambda run,case: run/"midi"/(case+"--inventory.mid")
    else:
        data = [readings(run/"audit" if (run/"audit").exists() else run) for run in runs]
        labels = sorted((runs[0]/"synth/cori").glob("*.lab"))
        texts = {f.name.split("--")[0]:f.read_text() for f in labels}
        lex = prepare_lexicon("\n".join(texts.values()),bank/"pronunciation.dict","english_uk_mfa")
        path = lambda run,case: run/(case+".mid")
    voice = Voice(read_voice(bank),lex)
    records,controls = [],[]
    for case,text in texts.items():
        curves = []
        for run in runs:
            midi = path(run,case)
            if midi.exists():
                score = performance(midi,voice.bank,PRELUDE)
                curves.append(np.array([(0,0),*score["wheel"]]).T)
        plans = []
        def capture(words,mark,phones,ranges,lengths,targets):
            plans.extend((w,hz,i,len(words)) for i,(w,hz) in enumerate(targets))
        voice.plan(text,observe_clause=capture)
        if calibration:
            ids = sorted(j for c,j in data[0] if c==case)
            labels = [data[0][case,j]["word"] for j in ids]
            mapping = inventory_positions([p[0] for p in plans],labels)
        for j,(word,hz,i,n) in enumerate(plans):
            if calibration and j not in mapping:
                continue
            key = case,ids[mapping[j]] if calibration else j
            if not all(key in run for run in data):
                continue
            rows = [run[key] for run in data]
            if any(row["word"]!=word for row in rows):
                raise ValueError("Text and comparison labels disagree")
            values = [rows[0]["original_pitch_hz"],hz,*(r["generated_pitch_hz"] for r in rows)]
            if all(values):
                if len(curves)==len(rows):
                    wheels = []
                    for r,(t,bend) in zip(rows,curves,strict=True):
                        times = np.linspace(float(r["generated_start"]),float(r["generated_end"]),60)*RATE
                        changes = bend[np.searchsorted(t,times,side="right")-1]
                        wheels.append(changes.mean()*100*voice.bank["bend_range"]/8192)
                    controls.append(wheels)
                records.append([i,n,*list(1200*np.log2(np.asarray(values,float)/214))])
    values = np.asarray(records)
    pos,length,ref,plan = values[:,:4].T
    for name,mask in (("all",length>0),("first",pos==0),("last",pos==length-1),
                      ("interior",(pos>0)&(pos<length-1)),("low",plan<-150),("high",plan>150)):
        if not mask.any():
            continue
        pitches = values[mask,2:]
        if len(controls)==len(records):
            print(name,"mean wheel cents",np.asarray(controls)[mask].mean(0).round(1))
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
