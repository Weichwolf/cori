#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare cycle-to-cycle change in low and high bands of aligned voiced vowels."""

import argparse
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

from experiments.archive.bank import RATE
from experiments.archive.measure_bend_spectrum import vowels
from experiments.archive.pitch_feedback import contour


def residual(bands, centre, period):
    """Energy left after subtracting a cycle, relative to the two input cycles."""
    offsets = np.arange(-round(.008*RATE), round(.008*RATE))
    t = centre+offsets-period/2
    def at(time):
        k = np.floor(time).astype(int)
        weight = time-k
        return bands[:,k]*(1-weight)+bands[:,k+1]*weight
    left,right = at(t),at(t+period)
    power = np.mean(left**2+right**2,axis=1)
    difference = np.mean((right-left)**2,axis=1)
    return 10*np.log10((1+difference)/(1+power)), 10*np.log10(1+power)


def analyse(folder, stem):
    rate, pcm = wavfile.read(folder/"clips"/(stem+".wav"))
    if rate!=RATE or pcm.ndim!=1 or pcm.dtype!=np.int16:
        raise ValueError("Expected mono 44.1 kHz PCM16")
    labels = vowels(folder/"grids"/(stem+".TextGrid"))
    bands = np.stack([sosfiltfilt(butter(4, f, btype="bandpass", fs=RATE, output="sos"),pcm)
                      for f in [(90,1000),(1000,3000),(3000,7500)]])
    pitches = contour(pcm, np.array([i for _,i,_ in labels],dtype=int))[0]
    result = {}
    for j,((_,t,duration),cents) in enumerate(zip(labels,pitches,strict=True)):
        if duration>=.045 and np.isfinite(cents) and .014*RATE<t<len(pcm)-.014*RATE:
            period = RATE/(214*2**(cents/1200))
            r,p = residual(bands,t,period)
            result[j] = np.r_[r,p-p[0]]
    return [p for p,_,_ in labels],result


def regions(folder, name, bank_path):
    """Stratify matched vowels by proximity to a splice on the MIDI clock."""
    from experiments.archive.measure_joins import transitions
    from experiments.archive.midi_speech import performance
    from experiments.archive.speech import PRELUDE, read_voice

    bank = read_voice(bank_path)
    units = {u["file"]:u for u in bank["units"]}
    groups = {}
    for path in sorted((folder/"clips").glob("*--"+name+".wav")):
        case = path.stem.split("--")[0]
        midi = folder/"midi"/(path.stem+".mid")
        if not midi.exists():
            midi = folder/(case+".mid")
        score = performance(midi,bank,PRELUDE)
        joins = [(frame, "held" if units[left].get("loop") or units[right].get("loop")
                  else "direct") for frame,_,kind,left,right in transitions(score,units,True)
                 if kind=="join"]
        labels = vowels(folder/"grids"/(path.stem+".TextGrid"))
        for i,(_,t,_) in enumerate(labels):
            distance,kind = min(((abs(t-a)/RATE,k) for a,k in joins),default=(1., "away"))
            groups[case,i] = kind if distance<=.010 else "away" if distance>=.020 else "near"
    return groups


def matched(folder, name, groups=None):
    pairs = {}
    for path in sorted((folder/"clips").glob("*--"+name+".wav")):
        case = path.stem.split("--")[0]
        a,ref = analyse(folder,case+"--original")
        b,syn = analyse(folder,path.stem)
        for i,j,n in SequenceMatcher(None,a,b,autojunk=False).get_matching_blocks():
            for k in range(n):
                if i+k in ref and j+k in syn:
                    kind = groups[case,j+k] if groups is not None else "all"
                    pairs[case,i+k,kind] = ref[i+k],syn[j+k]
    return pairs


def report(entries, banks=None):
    if banks and len(banks)!=len(entries):
        raise ValueError("Provide one bank per render for region comparisons")
    runs = []
    for i,(folder,name) in enumerate(entries):
        group = regions(Path(folder),name,banks[i]) if banks else None
        runs.append(matched(Path(folder),name,group))
    shared = set.intersection(*(set(run) for run in runs))
    if not shared:
        raise ValueError("No shared voiced vowels")
    for kind in sorted({k[-1] for k in shared}):
        keys = sorted(k for k in shared if k[-1]==kind)
        original = np.array([runs[0][k][0] for k in keys])
        print(kind,len(keys),"matched. Median cycle residual and relative band level in dB")
        print("book",np.median(original,axis=0).round(2))
        for (folder,name),run in zip(entries,runs,strict=True):
            if not np.array_equal(original,[run[k][0] for k in keys]):
                raise ValueError("Book references differ")
            print(folder,name,np.median([run[k][1] for k in keys],axis=0).round(2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", action="append", nargs=2, required=True)
    parser.add_argument("--bank", action="append", type=Path)
    args = parser.parse_args()
    report(args.entry,args.bank)
