#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure time-varying spectral contrast in individual inventory recordings."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from experiments.archive.bank import RATE
from training.corpus.alignment_io import load_pcm
from experiments.archive.phone_envelope import RESERVED, SIZE, WINDOW, anchors_for, family, spectrum
from experiments.archive.speech import pcm_file, read_voice


def positions(unit, grid):
    """Approximate the original clock between the stored phone centres."""
    a,b = unit["source_start"],unit["source_stop"]
    return np.rint(a+(grid-unit["start"])*(b-a)/(unit["stop"]-unit["start"])).astype(int)


def profiles(x, centres, rate):
    size = SIZE*rate//RATE
    offsets = np.arange(size)-size//2
    windows = x[(centres[:,None]+offsets).clip(0,len(x)-1)]/32768.
    bins = np.fft.rfft(windows*WINDOW[::RATE//rate]/(size/2))
    values = spectrum(np.pad(bins,((0,0),(0,(SIZE-size)//2))).T).T
    level = 10*np.log10(1e-10+np.sum(abs(bins)**2,axis=1)*4/3)
    return gaussian_filter1d(values-values.mean(axis=1,keepdims=True),1.,axis=1),level


def collect(corpus,bank):
    cache = {}
    for unit in read_voice(bank)["units"]:
        if unit["track"] in RESERVED:
            raise ValueError("Expected inventory samples only")
        if unit.get("loop") or unit.get("inhale"):
            continue
        rate = unit.get("storage_rate",RATE)
        pcm = np.asarray(pcm_file(bank,unit["file"],raw=True,expected_rate=rate))
        original = load_pcm(corpus/"decoded",unit["track"],cache)
        grid = np.arange(unit["start"]+round(.018*RATE),unit["stop"]-round(.018*RATE),round(.005*RATE))
        if len(grid)<6:
            continue
        recorded = profiles(original,positions(unit,grid),RATE)
        stored = profiles(pcm,np.rint(grid*rate/RATE).astype(int),rate)
        anchors = np.asarray(anchors_for(unit))
        labels = np.asarray([family(p) for p in unit["phones"]])
        kind = labels[abs(grid[:,None]-anchors).argmin(axis=1)]
        voiced = (recorded[1]>-45)&(stored[1]>-45)
        for step in (1,4,8):
            if len(grid)<=step:
                continue
            valid = voiced[:-step]&voiced[step:]
            deltas = [spec[step:]-spec[:-step] for spec,_ in (recorded,stored)]
            for name in ("V","N","F","C"):
                keep = valid&(kind[:-step]==name)&(kind[step:]==name)
                if keep.any():
                    yield (name,step*5),np.column_stack(
                        [delta[keep].std(axis=1) for delta in deltas+[deltas[1]-deltas[0]]]+
                        [abs(level[step:]-level[:-step])[keep] for _,level in (recorded,stored)])


def playback(directory,variant):
    """Measure the middle 20 ms at equal physical times in each render."""
    from difflib import SequenceMatcher
    from scipy.io import wavfile
    from experiments.archive.measure_bend_spectrum import vowels

    def read(stem):
        rate,pcm = wavfile.read(directory/"clips"/(stem+".wav"))
        if rate!=RATE or pcm.ndim!=1 or pcm.dtype!=np.int16:
            raise ValueError("Expected mono 44.1 kHz PCM16")
        labels = vowels(directory/"grids"/(stem+".TextGrid"))
        centres = np.array([t for _,t,_ in labels])
        grid = centres[:,None]+np.array([-round(.010*RATE),round(.010*RATE)])
        shape,level = profiles(pcm,grid.ravel().astype(int),rate)
        return labels,shape[1::2]-shape[::2],level.reshape(-1,2)

    result = {}
    for path in sorted((directory/"clips").glob("*--"+variant+".wav")):
        case = path.stem.split("--")[0]
        a,x,lx = read(case+"--original")
        b,y,ly = read(path.stem)
        match = SequenceMatcher(None,[p[0] for p in a],[p[0] for p in b],autojunk=False)
        for i,j,n in match.get_matching_blocks():
            for k in range(n):
                left,right = i+k,j+k
                if min(a[left][2],b[right][2])<.045 or min(lx[left].min(),ly[right].min())<=-45:
                    continue
                result[case,left] = (x[left].std(),y[right].std(),(x[left]-y[right]).std(),
                                     abs(lx[left,1]-lx[left,0]),abs(ly[right,1]-ly[right,0]))
    return result


def compare(entries):
    runs = [playback(Path(folder),variant) for folder,variant in entries]
    keys = sorted(set.intersection(*(set(run) for run in runs)))
    if not keys:
        raise ValueError("No comparable vowels")
    baseline = np.asarray([runs[0][k] for k in keys])
    print("Shared vowels",len(keys),"spectral change (book, MIDI, difference), level (book, MIDI)")
    for (folder,variant),run in zip(entries,runs,strict=True):
        values = np.asarray([run[k] for k in keys])
        if not np.array_equal(values[:,[0,3]],baseline[:,[0,3]]):
            raise ValueError("Expected identical audiobook references")
        print(folder,variant,np.median(values,axis=0).round(3))


def report(corpus,bank):
    groups = defaultdict(list)
    for key,values in collect(corpus,bank):
        groups[key].append(values)
    print("Family, ms, pairs, median spectral motion (source, bank, difference), level motion (source, bank)")
    for key in sorted(groups):
        rows = np.vstack(groups[key])
        print(*key,len(rows),np.median(rows,axis=0).round(3))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path,nargs="?")
    parser.add_argument("bank",type=Path,nargs="?")
    parser.add_argument("--entry",action="append",nargs=2)
    args = parser.parse_args()
    if args.entry and not args.corpus:
        compare(args.entry)
    elif args.corpus and args.bank and not args.entry:
        report(args.corpus,args.bank)
    else:
        parser.error("Expected corpus and bank, or render entries")
