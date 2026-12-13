#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare speech level across linked words with fixed MIDI timing."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from inference.frontend.text import SONORANTS, VOWELS, WORD, phone
from experiments.archive.breath import levels
from training.corpus.alignment_io import read_tier
from experiments.archive.measure_vowel_energy import performance


def category(label):
    if label[0] in VOWELS:
        return "V"
    if label[0] in SONORANTS:
        return "R"
    if label in ("p","b","t","d","k","ɡ"):
        return "P"
    return "F"


def links(grid):
    sounds = [(a,b,phone(p)) for a,b,p in read_tier(grid,"phones")]
    words = [(a,b,w) for a,b,w in read_tier(grid,"words") if WORD.fullmatch(w)]
    starts = {round(a*RATE):p for a,b,p in sounds}
    ends = {round(b*RATE):p for a,b,p in sounds}
    result = {}
    for i,((a,b,w),(c,d,u)) in enumerate(zip(words,words[1:])):
        if c-b>.015 or min(b-a,d-c)<.04:
            continue
        left,right = ends.get(round(b*RATE)),starts.get(round(c*RATE))
        if left and right:
            key = i,w,u,category(left)+category(right)
            result[key] = round((b+c)*RATE/2)
    return result


def windows(path, centres):
    rate,pcm = wavfile.read(path)
    if rate!=RATE or pcm.ndim!=1 or pcm.dtype!=np.int16:
        raise ValueError("Expected mono PCM16 at 44.1 kHz")
    grid = np.asarray(centres)[:,None]+np.arange(-3,4)*round(.010*RATE)
    db = levels(pcm,grid.ravel()).reshape(-1,7)
    return db-db.mean(axis=1,keepdims=True),len(pcm)


def measure(entries):
    root,baseline = entries[0]
    groups = defaultdict(list)
    controls = np.zeros(len(entries),dtype=int)
    for wav in sorted((root/"clips").glob("*--original.wav")):
        case = wav.stem.split("--")[0]
        ref = links(root/"grids"/(wav.stem+".TextGrid"))
        syn = links(root/"grids"/f"{case}--{baseline}.TextGrid")
        keys = sorted(ref.keys() & syn.keys())
        if not keys:
            continue
        reference,_ = windows(wav,[ref[k] for k in keys])
        takes = [reference]
        for i,(folder,variant) in enumerate(entries):
            stem = case+"--"+variant
            path = folder/"midi"/(stem+".mid")
            notes,count = performance(path if path.exists() else folder/(case+".mid"))
            values,size = windows(folder/"clips"/(stem+".wav"),[syn[k] for k in keys])
            if not i:
                original = notes,size
            elif (notes,size)!=original or wav.read_bytes()!=(folder/"clips"/wav.name).read_bytes():
                raise ValueError(f"Different reference or non-CC2 performance in {stem}")
            controls[i] += count
            takes.append(values)
        for key,values in zip(keys,np.stack(takes,axis=1),strict=True):
            groups[key[-1]].append(values)
            groups["all"].append(values)
    if not groups:
        raise ValueError("No comparable boundaries")
    result = dict(cc2=controls.tolist())
    for name,rows in sorted(groups.items()):
        x = np.array(rows)
        result[name] = dict(count=len(rows),span_db=np.ptp(x,axis=2).mean(axis=0).round(3).tolist(),
                            shape_mae_db=np.abs(x[:,1:]-x[:,:1]).mean(axis=(0,2)).round(3).tolist())
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry",action="append",nargs=2,required=True)
    args = parser.parse_args()
    print(json.dumps(measure([(Path(f),v) for f,v in args.entry]),indent=2))
