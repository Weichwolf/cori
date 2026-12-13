#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare consonant burst contrast with aligned audiobook recordings."""

import argparse
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from experiments.archive.bank import RATE
from inference.frontend.text import SILENCE, phone
from training.corpus.alignment_io import read_tier
from experiments.evaluation.compare_book import audio
from experiments.archive.phone_envelope import family


def contrast(signal, intervals):
    """Measure peak 1 ms energy relative to a centred 20 ms neighbourhood."""
    high = sosfiltfilt(butter(4,[4000,10000],btype="bandpass",fs=RATE,output="sos"),signal)
    power = np.r_[0.,np.cumsum(high**2)]
    short,long = round(.0005*RATE),round(.010*RATE)
    positions = np.arange(long,len(signal)-long)
    fast = (power[positions+short]-power[positions-short])/(2*short)
    slow = (power[positions+long]-power[positions-long])/(2*long)
    floor = max(1e-14,np.mean(signal**2)*1e-5)
    result = []
    for a,b,label in intervals:
        lo,hi = max(0,round(a*RATE)-long),min(len(fast),round(b*RATE)-long)
        value = None
        if hi>lo and family(label)=="C":
            k = lo+np.argmax(fast[lo:hi])
            if fast[k]>floor:
                value = 10*np.log10(fast[k]/max(floor,slow[k]))
        result.append((label,value))
    return result


def read(folder,stem):
    signal = audio(folder/"clips"/(stem+".wav"))
    marks = [(a,b,phone(p)) for a,b,p in read_tier(folder/"grids"/(stem+".TextGrid"),"phones")
             if phone(p) not in (None,SILENCE)]
    return contrast(signal,marks)


def compare(folder,variant):
    pairs = {}
    for path in sorted((folder/"clips").glob(f"*--{variant}.wav")):
        case = path.stem.split("--")[0]
        ref = read(folder,case+"--original")
        gen = read(folder,path.stem)
        match = SequenceMatcher(None,[p for p,_ in ref],[p for p,_ in gen],autojunk=False)
        for i,j,n in match.get_matching_blocks():
            for k in range(n):
                p,a = ref[i+k]
                _,b = gen[j+k]
                if a is not None and b is not None:
                    pairs[case,i+k,p] = a,b
    return pairs


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry",nargs=2,action="append",required=True)
    args = parser.parse_args()
    studies = [compare(Path(d),n) for d,n in args.entry]
    shared = sorted(set.intersection(*(set(s) for s in studies)))
    if not shared:
        parser.error("No shared consonants")
    reference = np.array([studies[0][k][0] for k in shared])
    for (d,n),s in zip(args.entry,studies,strict=True):
        a,b = np.array([s[k] for k in shared]).T
        if not np.array_equal(a,reference):
            raise ValueError("Reference contrast differs")
        print(d,n,len(a),"median and p95 dB",np.percentile([a,b],[50,95],axis=1).round(3),
              "mean absolute difference",round(np.mean(abs(a-b)),3))
