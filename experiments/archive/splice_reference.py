#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare the same MIDI joins with the same relative positions in read vowels."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, WORD, phone
from training.corpus.alignment_io import read_tier
from experiments.archive.compare_phase import spectral_motion
from experiments.archive.measure_join_motion import motion
from experiments.archive.measure_joins import transitions
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, read_voice

MARGIN = .023


def vowels(grid):
    words = [(w,a,b) for a,b,w in read_tier(grid,"words") if WORD.fullmatch(w)]
    phones = [(phone(p),a,b) for a,b,p in read_tier(grid,"phones")]
    for i,(w,a,b) in enumerate(words):
        segment = [(p,x,y) for p,x,y in phones if p and p[0] in VOWELS and a<=(x+y)/2<b]
        labels = tuple(p for p,_,_ in segment)
        for j,(p,x,y) in enumerate(segment):
            yield (i,w,labels,j),(p,x,y)


def position(t,label,source,target):
    """Require matching word, vowel sequence and clear voiced window margins."""
    for key,(p,a,b) in source.items():
        if p!=label or not a+MARGIN<=t<=b-MARGIN or key not in target:
            continue
        _,start,stop = target[key]
        fraction = (t-a)/(b-a)
        ref = start+fraction*(stop-start)
        if start+MARGIN<=ref<=stop-MARGIN:
            return ref


def metrics(x,t):
    if min(t,len(x)-t)<MARGIN*RATE:
        return None
    measured = motion(x,t)
    if measured is not None:
        return measured+spectral_motion(x,t)


def read(path):
    rate,x = wavfile.read(path)
    if rate!=RATE or x.ndim!=1 or x.dtype!=np.int16:
        raise ValueError("Expected mono PCM16 at 44.1 kHz")
    return x


def isolate(score,bank,positions):
    """Remove BP12 and then wheel modulation, retaining the sample phase clock."""
    from functools import lru_cache
    from experiments.archive.intonation import PHASE_ONE, mix_bent, wheel_phase
    from experiments.archive.measure_bend_spectrum import neutral
    from experiments.archive.speech import pcm_file

    @lru_cache(maxsize=256)
    def load(path):
        return pcm_file(bank,path,raw=True)
    dry = dict(score,balance=[],filter_changes=[])
    phase = wheel_phase(dry)
    flat = neutral(dry,phase)
    indices = {key:round(phase[t]/PHASE_ONE) for key,t in positions.items()}
    return (mix_bent(dry,load),mix_bent(flat,load)),(positions,indices)


def compare(grids,entries,*,diagnose=False):
    banks = [read_voice(bank) for _,bank in entries]
    units = [{u["file"]:u for u in bank["units"]} for bank in banks]
    runs = []
    for folder,_ in entries:
        files = sorted((folder/"midi").glob("*.mid")) or sorted(folder.glob("*.mid"))
        runs.append({p.stem.split("--")[0]:p for p in files})
    if any(run.keys()!=runs[0].keys() for run in runs):
        raise ValueError("Expected common passages")
    selected = []
    types = []
    total = 0
    for case in sorted(runs[0]):
        original = case+"--original"
        ref = dict(vowels(grids/(original+".TextGrid")))
        audio = read(entries[0][0]/"clips"/(original+".wav"))
        signals,anchors = [],[]
        for i,(folder,_) in enumerate(entries):
            path = runs[i][case]
            stem = path.stem if "--" in path.stem else case+"--python"
            signals.append(read(folder/"clips"/(stem+".wav")))
            if i==0:
                baseline = dict(vowels(grids/(stem+".TextGrid")))
            score = performance(path,banks[i],PRELUDE)
            anchors.append({(j,p,l,r):t for j,(t,p,k,l,r) in transitions(score,units[i],indexed=True)
                            if k=="join"})
        if diagnose:
            if len(entries)!=1:
                raise ValueError("Use one MIDI run for the control diagnostic")
            extra,positions = isolate(score,entries[0][1],anchors[0])
            signals.extend(extra)
            anchors.extend(positions)
        total += len(anchors[0])
        for key in sorted(set.intersection(*(set(a) for a in anchors))):
            ref_time = position(anchors[0][key]/RATE,key[1],baseline,ref)
            if ref_time is None:
                continue
            row = [metrics(audio,round(ref_time*RATE))]
            row.extend(metrics(x,a[key]) for x,a in zip(signals,anchors,strict=True))
            if None not in row:
                selected.append(row)
                types.append("enter" if units[0][key[3]].get("loop") else
                             "exit" if units[0][key[2]].get("loop") else "direct")
    if not selected:
        raise ValueError("No comparable joins")
    print(len(selected),"voiced matched joins of",total)
    print("Pitch step and curvature (cents), level and mel step and curvature (dB)")
    labels = ["recorded"]+[p.name for p,_ in entries]
    if diagnose:
        labels.extend(["no_filter","no_filter_or_bend"])
    for name,values in zip(labels,np.asarray(selected).transpose(1,0,2),strict=True):
        print(name,np.percentile(values,[50,90],axis=0).round(3))
        for kind in sorted(set(types)):
            group = values[np.array(types)==kind]
            print(kind,len(group),np.median(group,axis=0).round(3))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grids",type=Path)
    parser.add_argument("--entry",type=Path,nargs=2,action="append",required=True)
    parser.add_argument("--diagnose",action="store_true")
    args = parser.parse_args()
    compare(args.grids,args.entry,diagnose=args.diagnose)
