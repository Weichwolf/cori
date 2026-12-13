#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare vowel spectra at three positions using independent phone alignments."""

import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, phone
from training.corpus.alignment_io import read_tier
from experiments.archive.measure_joins import ANALYSIS_RATE, FRAME, filters
from experiments.archive.vowel_pitch import FRACTIONS


def profiles(directory, stem):
    rate,pcm = wavfile.read(directory/"clips"/(stem+".wav"))
    if rate != RATE or pcm.ndim != 1 or pcm.dtype != np.int16:
        raise ValueError("Expected mono PCM16 at the speech bank rate")
    signal = resample_poly(pcm.astype(float)/32768,ANALYSIS_RATE,RATE)
    window = np.hanning(FRAME+1)[:-1]
    offsets = np.arange(FRAME)-FRAME//2
    weights = filters()
    result = []
    for start,end,label in read_tier(directory/"grids"/(stem+".TextGrid"),"phones"):
        p = phone(label)
        if not p or p[0] not in VOWELS:
            continue
        times = start+np.array(FRACTIONS)*(end-start)
        indices = np.rint(times[:,None]*ANALYSIS_RATE).astype(int)+offsets
        spec = None
        if end-start>=.060 and indices.min()>=0 and indices.max()<len(signal):
            z = np.fft.rfft(signal[indices]*window,n=512)/window.sum()
            db = 10*np.log10(np.maximum(1e-9,abs(z)**2@weights.T))
            spec = db-db.mean(axis=1,keepdims=True)
        result.append((p,spec))
    return result


def pairs(directory, variant):
    data = {}
    for path in sorted((directory/"clips").glob(f"*--{variant}.wav")):
        name = path.stem.split("--")[0]
        ref = profiles(directory,name+"--original")
        syn = profiles(directory,path.stem)
        matches = SequenceMatcher(None,[p for p,_ in ref],[p for p,_ in syn],autojunk=False)
        for i,j,n in matches.get_matching_blocks():
            for k in range(n):
                a,b = ref[i+k][1],syn[j+k][1]
                if a is not None and b is not None:
                    data[name,i+k] = a,b
    return data


def summary(rows):
    a,b = np.array(rows).transpose(1,0,2,3)
    delta = b-a
    def motion(x):
        return round(float(np.median(np.std(x[:,-1]-x[:,0],axis=1))),3)
    return dict(vowels=len(rows),distance_db=np.median(np.std(delta,axis=2),axis=0).round(3).tolist(),
                reference_motion_db=motion(a),generated_motion_db=motion(b),motion_error_db=motion(delta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("baseline_variant")
    parser.add_argument("directory",type=Path)
    parser.add_argument("variants",nargs="+")
    args = parser.parse_args()
    data = {"baseline":pairs(args.baseline,args.baseline_variant)}
    for name in args.variants:
        data[name] = pairs(args.directory,name)
    shared = sorted(set.intersection(*(set(v) for v in data.values())))
    if not shared:
        parser.error("No common vowel alignments")
    report = {}
    for name,rows in data.items():
        if any(not np.array_equal(rows[k][0],data["baseline"][k][0]) for k in shared):
            parser.error("Reference recordings or alignments differ")
        report[name] = dict(eligible_pairs=len(rows),**summary([rows[k] for k in shared]))
    print(json.dumps(report,indent=2))
