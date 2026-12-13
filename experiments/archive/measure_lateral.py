#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare matched L or D centres and transitions into the following vowel."""

import argparse
import json
from pathlib import Path

import numpy as np

from inference.frontend.text import VOWELS, phone
from training.corpus.alignment_io import read_tier
from experiments.evaluation.compare_book import audio, slice_audio, spectral_measure, words
from experiments.archive.lateral import labels


def spans(grid,target="l"):
    seq = [(a,b,phone(p)) for a,b,p in read_tier(grid,"phones")]
    for i,(start,end,word) in enumerate(words(grid)):
        parts = [(a,b,p) for a,b,p in seq if start<=(a+b)/2<end]
        ordinal = 0
        for j,(a,b,p) in enumerate(parts):
            if p!=target:
                continue
            following = parts[j+1] if j+1<len(parts) else None
            vowel = following[2] if following and following[2] and following[2][0] in VOWELS else None
            stop = sum(following[:2])/2 if vowel else b
            yield (i,word,ordinal,vowel),(a,b,stop)
            ordinal += 1


def joins(corpus,bank,run,target="l",variant="ɫ"):
    """Count adjacent halves with conflicting inventory allophones."""
    units = json.loads((bank/'bank.json').read_bytes())["units"]
    source = {units[i]["file"]:raw for i,raw in labels(corpus,units,target).items()}
    mismatch = total = 0
    for path in sorted(run.glob("*.plan.json")):
        events = json.loads(path.read_bytes())["events"]
        for a,b in zip(events,events[1:]):
            if a["phones"][-1]==b["phones"][0]==target:
                total += 1
                mismatch += (source[a["file"]][-1]==variant)!=(source[b["file"]][0]==variant)
    return mismatch,total


def compare(runs,target="l"):
    paths = sorted(p.stem for p in runs[0].glob("*.mid"))
    if any(sorted(p.stem for p in run.glob("*.mid"))!=paths for run in runs):
        raise ValueError("Expected identical cases")
    records = []
    for case in paths:
        cases = [(runs[0],case+"--original")]+[(run,case+"--python") for run in runs]
        data = [dict(spans(run/"audit/grids"/(stem+".TextGrid"),target)) for run,stem in cases]
        waves = [audio(run/"clips"/(stem+".wav")) for run,stem in cases]
        for key in data[0]:
            if not all(key in d for d in data):
                continue
            durations,features = [],[]
            for d,wave in zip(data,waves,strict=True):
                a,b,end = d[key]
                durations.append((b-a)*1000)
                features.append(spectral_measure(slice_audio(wave,a,end))[0])
            mel = np.mean(abs(np.array(features[1:])-features[0]),axis=(1,2))
            timing = np.abs(np.array(durations[1:])-durations[0])
            records.append((key,mel,timing))
    for name,vowel in (("before vowel",True),("other",False)):
        subset = [(m,t) for key,m,t in records if bool(key[-1])==vowel]
        if subset:
            print(name,len(subset),"mean Mel dB and duration MAE ms")
            print(np.mean(subset,axis=0).round(3))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs",nargs="+",type=Path)
    cli.add_argument("--corpus",type=Path)
    cli.add_argument("--banks",nargs="+",type=Path)
    cli.add_argument("--dental",action="store_true")
    args = cli.parse_args()
    target,variant = ("d","d̪") if args.dental else ("l","ɫ")
    if bool(args.banks)!=bool(args.corpus):
        cli.error("Give both banks and inventory corpus to measure mixed joins")
    if args.banks:
        for bank,run in zip(args.banks,args.runs,strict=True):
            print(bank.name,"mixed and total",target,"joins",joins(args.corpus,bank,run,target,variant))
    compare(args.runs,target)
