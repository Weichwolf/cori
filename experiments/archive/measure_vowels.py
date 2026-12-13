#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare intra-vowel F0 movement on separately aligned audiobook and MIDI clips."""

import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, phone
from experiments.archive.build_bank import level_and_pitch
from training.corpus.alignment_io import read_tier
from experiments.archive.vowel_pitch import FRACTIONS


def contours(directory, stem):
    rate,pcm = wavfile.read(directory/"clips"/(stem+".wav"))
    if rate!=RATE or pcm.ndim!=1:
        raise ValueError("Expected mono 44.1 kHz audio")
    result = []
    for start,end,label in read_tier(directory/"grids"/(stem+".TextGrid"),"phones"):
        p = phone(label)
        if not p or p[0] not in VOWELS:
            continue
        span = end-start
        pitches = [level_and_pitch(pcm,round((start+span*t)*RATE))[1] for t in FRACTIONS]
        valid = span >= .06 and min(pitches)>115 and max(pitches)<365
        curve = 1200*np.log2(pitches) if valid else None
        result.append((p,curve,span))
    return result


def summarize(rows):
    ref = np.array([a for a,b in rows])
    syn = np.array([b for a,b in rows])
    ok = abs(ref)>=60
    return dict(comparable=len(rows),distinct_slopes=int(ok.sum()),
                direction_agreement=round(float(np.mean(ref[ok]*syn[ok]>0)),4) if ok.any() else None,
                median_slope_error=round(float(np.median(abs(ref-syn))),2) if rows else None,
                original_motion=round(float(np.median(abs(ref))),2) if rows else None,
                generated_motion=round(float(np.median(abs(syn))),2) if rows else None)


def measure(directory, variant, paired=None):
    rows,eligible = [],0
    cases = {}
    for path in sorted((directory/"clips").glob(f"*--{variant}.wav")):
        name = path.stem.split("--")[0]
        ref = contours(directory,name+"--original")
        syn = contours(directory,path.stem)
        eligible += sum(c is not None for _,c,_ in ref)
        matches = SequenceMatcher(None,[p for p,_,_ in ref],[p for p,_,_ in syn],autojunk=False)
        selected = []
        for i,j,n in matches.get_matching_blocks():
            for k in range(n):
                a,b = ref[i+k][1],syn[j+k][1]
                if a is not None and b is not None:
                    selected.append((a[-1]-a[0],b[-1]-b[0]))
                    if paired is not None:
                        paired[name,i+k] = selected[-1]
        cases[name] = summarize(selected)
        rows.extend(selected)
    if not rows:
        raise ValueError("No comparable voiced vowels")
    return dict(eligible=eligible,**summarize(rows),cases=cases)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("variant")
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--baseline-variant")
    args = parser.parse_args()
    current = {}
    data = measure(args.directory,args.variant,current)
    if args.baseline:
        baseline = {}
        measure(args.baseline,args.baseline_variant or args.variant,baseline)
        shared = sorted(current.keys() & baseline.keys())
        if not shared or any(current[key][0]!=baseline[key][0] for key in shared):
            raise ValueError("Expected matching reference vowels in both sets")
        data["paired"] = {"baseline":summarize([baseline[k] for k in shared]),
                          "current":summarize([current[k] for k in shared])}
    report = args.directory/(args.variant+"-motion.json")
    report.write_text(json.dumps(data,indent=2)+"\n")
    print(args.variant,{k:v for k,v in data.items() if k!="cases"})
