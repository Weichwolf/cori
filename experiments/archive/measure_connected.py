#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Audit actual MIDI sample choices and compare the same word boundaries."""

import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from experiments.evaluation.compare_book import audio, spectral_measure, rms
from experiments.archive.link_usage import Links
from experiments.archive.measure_links import links
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, Voice, prepare_lexicon, read_voice


def collect(folder,source,variant,lexicon):
    bank = read_voice(source)
    voice = Voice(bank,lexicon)
    voice.expression = tracker = Links(bank,source,voice.inventory)
    transitions = {}
    for lab in sorted((folder/"synth/cori").glob("*--"+variant+".lab")):
        case = lab.stem.split("--")[0]
        tracker.trace = []
        score = voice.plan(lab.read_text())
        midi = folder/"midi"/(lab.stem+".mid")
        replay = performance(midi if midi.exists() else folder/(case+".mid"),bank,PRELUDE)
        if [e["file"] for e in score["events"]]!=[e["file"] for e in replay["events"]]:
            raise ValueError(f"Different MIDI selections for {case}")
        ref = links(folder/"grids"/(case+"--original.TextGrid"))
        syn = links(folder/"grids"/(lab.stem+".TextGrid"))
        x = audio(folder/"clips"/(case+"--original.wav"))
        y = audio(folder/"clips"/(lab.stem+".wav"))
        for key in sorted(ref.keys()&syn.keys()):
            i,w,u,kind = key
            if i>=len(tracker.trace) or tracker.trace[i][:2]!=(w,u):
                continue
            a,b = ref[key],syn[key]
            half = round(.06*RATE)
            if min(a,b,len(x)-a,len(y)-b)<half:
                continue
            left = spectral_measure(x[a-half:a+half])[0]
            right = spectral_measure(y[b-half:b+half])[0]
            transitions[(case,*key)] = (tracker.trace[i][2],a/RATE,b/RATE,rms(left-right))
    return tracker.summary,transitions


def compare(entries,output,g2p):
    folder,source,variant = entries[0]
    texts = [lab.read_text() for lab in (folder/"synth/cori").glob("*--"+variant+".lab")]
    lexicon = prepare_lexicon(" ".join(texts),source/"pronunciation.dict",g2p)
    data = []
    for run,bank,label in entries:
        for ref in (folder/"clips").glob("*--original.wav"):
            if ref.read_bytes()!=(run/"clips"/ref.name).read_bytes():
                raise ValueError("Different reference recordings")
        stats,rows = collect(run,bank,label,lexicon)
        print(bank.name,stats,flush=True)
        data.append(rows)
    keys = sorted(set.intersection(*(set(rows) for rows in data)))
    if not keys:
        raise ValueError("No matched word boundaries")
    for group in (keys,[k for k in keys if not data[0][k][0] and data[-1][k][0]],
                  [k for k in keys if data[0][k][0] and not data[-1][k][0]]):
        if group:
            print(len(group),np.mean([[rows[k][-1] for rows in data] for k in group],axis=0).round(3))
    with output.open("x",newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["case","index","left","right","kind","reference_s",
                      *(bank.name+"_"+s for _,bank,_ in entries for s in ("linked","time_s","db"))])
        for k in keys:
            out.writerow([*k,data[0][k][1],*(rows[k][i] for rows in data for i in (0,2,3))])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry",nargs=3,action="append",required=True)
    parser.add_argument("--csv",type=Path,required=True)
    parser.add_argument("--g2p",default="english_uk_mfa")
    args = parser.parse_args()
    compare([(Path(d),Path(b),v) for d,b,v in args.entry],args.csv,args.g2p)
