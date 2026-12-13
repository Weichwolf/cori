#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare short-time periodicity at matched vowel centres in three recordings."""

import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, phone
from training.corpus.alignment_io import read_tier


def probe(pcm,centre):
    half = round(.010*RATE)
    x = pcm[centre-half:centre+half].astype(float)
    if len(x)!=2*half or np.std(x)<120:
        return None
    x -= x.mean()
    power = np.r_[0,np.cumsum(x*x)]
    lag = np.arange(RATE//355,RATE//120)
    dot = np.correlate(x,x,mode="full")[len(x)-1+lag]
    corr = 2*dot/(power[-1]-power[lag]+power[-lag-1])
    central = np.mean(x[half-120:half+120]**2)
    before,after = np.mean(x[:240]**2),np.mean(x[-240:]**2)
    difference = 10*np.log10((central+1)/np.sqrt((before+1)*(after+1)))
    return float(np.max(corr)),float(difference)


def vowels(folder,stem):
    rate,pcm = wavfile.read(folder/"clips"/(stem+".wav"))
    if rate!=RATE or pcm.ndim!=1:
        raise ValueError("Expected mono 44.1 kHz recording")
    for a,b,label in read_tier(folder/"grids"/(stem+".TextGrid"),"phones"):
        p = phone(label)
        if p and p[0] in VOWELS:
            yield p,probe(pcm,round(RATE*(a+b)/2)) if b-a>=.04 else None


def compare(folder,baseline):
    rows = []
    eligible = 0
    for path in sorted((folder/"clips").glob("*--original.wav")):
        if path.read_bytes()!=(baseline/"clips"/path.name).read_bytes():
            raise ValueError("Different reference recordings")
        original = list(vowels(folder,path.stem))
        eligible += sum(v is not None for _,v in original)
        pairs = []
        for source in (baseline,folder):
            rendered = list(vowels(source,path.stem.replace("--original","--python")))
            matches = SequenceMatcher(None,[p for p,_ in original],[p for p,_ in rendered],autojunk=False)
            pairs.append({i+k:rendered[j+k][1] for i,j,n in matches.get_matching_blocks()
                          for k in range(n) if rendered[j+k][1] is not None})
        for i in sorted(pairs[0].keys()&pairs[1].keys()):
            if original[i][1] is not None:
                rows.append((original[i][1],pairs[0][i],pairs[1][i]))
    if not rows:
        raise ValueError("No comparable vowels")
    report = dict(eligible=eligible,matched=len(rows))
    for name,values in zip(("original","baseline","candidate"),np.asarray(rows).transpose(1,2,0),strict=True):
        corr,delta = values
        report[name] = dict(median_periodicity=round(float(np.median(corr)),4),
                            p10_periodicity=round(float(np.percentile(corr,10)),4),
                            median_abs_level_db=round(float(np.median(abs(delta))),3),
                            over_5db=int(sum(abs(delta)>5)))
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("baseline",type=Path)
    args = parser.parse_args()
    report = compare(args.folder,args.baseline)
    (args.folder/"periodicity.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)
