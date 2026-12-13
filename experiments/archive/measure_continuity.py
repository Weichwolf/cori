#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare short pitch and level fluctuations in matched sustained vowels."""

import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, phone
from training.corpus.alignment_io import read_tier
from experiments.archive.pitch_feedback import contour


def vowels(folder,stem):
    rate,pcm = wavfile.read(folder/"clips"/(stem+".wav"))
    if rate!=RATE or pcm.ndim!=1 or pcm.dtype!=np.int16:
        raise ValueError("Expected mono PCM16 at 44.1 kHz")
    for a,b,label in read_tier(folder/"grids"/(stem+".TextGrid"),"phones"):
        p = phone(label)
        if not p or p[0] not in VOWELS:
            continue
        values = None
        if b-a>=.070:
            centres = round((a+b)*RATE/2)+np.rint(np.arange(-4,5)*.005*RATE).astype(int)
            pitch,level = contour(pcm,centres)
            if np.all(np.isfinite(pitch)):
                values = (abs(pitch[-1]-pitch[0]),abs(level[-1]-level[0]),
                          abs(np.diff(pitch,2)).mean(),abs(np.diff(level,2)).mean(),
                          np.max(abs(np.diff(pitch))))
        yield p,values


def pairs(folder,variant):
    matched = {}
    eligible = 0
    for path in sorted((folder/"clips").glob(f"*--{variant}.wav")):
        case = path.stem.split("--")[0]
        ref = list(vowels(folder,case+"--original"))
        syn = list(vowels(folder,path.stem))
        eligible += sum(v is not None for _,v in ref)
        pairs = SequenceMatcher(None,[p for p,_ in ref],[p for p,_ in syn],autojunk=False)
        for i,j,n in pairs.get_matching_blocks():
            for offset in range(n):
                a,b = ref[i+offset][1],syn[j+offset][1]
                if a is not None and b is not None:
                    matched[case,i+offset] = a,b
    if not matched:
        raise ValueError("No matched voiced vowels")
    return eligible,matched


def summary(eligible,matched):
    result = dict(eligible=eligible,matched=len(matched))
    names = ("pitch_span_cents","level_span_db","pitch_curvature_cents",
             "level_curvature_db","largest_step_cents")
    for name,values in zip(("original","generated"),np.asarray(matched).transpose(1,0,2)):
        result[name] = dict(zip(names,np.percentile(values,[50,90],axis=0).T.round(3).tolist()))
    return result


def measure(folder,variant):
    eligible,matched = pairs(folder,variant)
    return summary(eligible,list(matched.values()))


def compare(entries):
    labels = [label for _,label in entries]
    data = {(label if labels.count(label)==1 else f"{folder.name}/{label}"):pairs(folder,label)
            for folder,label in entries}
    if len(data)!=len(entries):
        raise ValueError("Expected distinct evaluation and variant names")
    shared = sorted(set.intersection(*(set(rows) for _,rows in data.values())))
    if not shared:
        raise ValueError("No shared voiced vowels")
    baseline = next(iter(data.values()))[1]
    report = {}
    for name,(eligible,rows) in data.items():
        if any(baseline[k][0]!=rows[k][0] for k in shared):
            raise ValueError("Reference recordings or alignments differ")
        report[name] = summary(eligible,[rows[k] for k in shared])
        report[name]["available"] = len(rows)
        report[name]["passages"] = {}
        for case in sorted({key[0] for key in shared}):
            subset = [rows[k] for k in shared if k[0]==case]
            stats = summary(len(subset),subset)
            del stats["eligible"]
            report[name]["passages"][case] = stats
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation",type=Path)
    parser.add_argument("variant")
    parser.add_argument("--compare",nargs=2,action="append",metavar=("FOLDER","VARIANT"))
    args = parser.parse_args()
    entries = [(args.evaluation,args.variant)]
    entries.extend((Path(path),name) for path,name in args.compare or [])
    print(json.dumps(compare(entries),indent=2))
