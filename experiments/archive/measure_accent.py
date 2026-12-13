#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure within-word prominence on common primary and non-primary vowels."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from inference.frontend.lexical_stress import load
from experiments.archive.measure_stress import aligned_spans
from experiments.archive.pitch_feedback import contour
from experiments.archive.vowel_pitch import FRACTIONS


def observations(folder, variant, stress):
    values = {}
    for path in sorted((folder/"clips").glob(f"*--{variant}.wav")):
        case = path.stem.split("--")[0]
        rate, pcm = wavfile.read(path)
        if rate != RATE or pcm.ndim != 1 or pcm.dtype != np.int16:
            raise ValueError("Expected mono PCM16 at 44.1 kHz")
        words = aligned_spans(folder/"grids"/(path.stem+".TextGrid"))
        for i,(word,vowels) in enumerate(words):
            primary = stress.get((word,len(vowels)))
            if primary is None:
                continue
            centres = [round((a+t*(b-a))*rate) for _,a,b in vowels for t in FRACTIONS]
            pitch,level = contour(pcm,np.array(centres))
            metrics = np.column_stack([pitch,level]).reshape(len(vowels),len(FRACTIONS),2)
            for j,(label,a,b) in enumerate(vowels):
                if j == primary or min(b-a,vowels[primary][2]-vowels[primary][1]) < .035:
                    continue
                key = (case,i,word,len(vowels),primary,j,vowels[primary][0],label)
                values[key] = metrics[primary]-metrics[j]
    return values


def compare(entries, dictionary, pairs=None):
    stress = load(dictionary)
    data = {}
    for folder,variant in entries:
        key = f"{folder.name}/{variant}"
        if key in data:
            raise ValueError(f"Duplicate entry {key}")
        data[key] = observations(folder,variant,stress)
        if not data[key]:
            raise ValueError(f"No usable observations for {key}")
    common = sorted(set.intersection(*(set(v) for v in data.values())))
    if not common:
        raise ValueError("No common accented vowel pairs")
    matrix = np.stack([[values[key] for key in common] for values in data.values()])
    if pairs:
        with pairs.open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case","word_index","word","vowel_count","primary_index",
                             "other_index","primary_label","other_label","fraction","metric",*data])
            for key,values in zip(common,matrix.transpose(1,2,3,0),strict=True):
                for fraction,knot in zip(FRACTIONS,values,strict=True):
                    for metric,row in zip(("cents","db"),knot,strict=True):
                        writer.writerow([*key,fraction,metric,
                                         *(round(v,2) if np.isfinite(v) else "" for v in row)])
    result = {}
    for i,name in enumerate(("cents","db")):
        x = matrix[:,:,:,i]
        valid = np.isfinite(x).all(axis=0)
        summary = {"pairs":len(common),"valid":valid.sum(axis=0).tolist()}
        x = np.where(valid,x,np.nan)
        for label,values in zip(data,x,strict=True):
            summary[label] = dict(median=np.nanmedian(values,axis=0).round(2).tolist(),
                                  mae=np.nanmean(abs(values-x[0]),axis=0).round(2).tolist())
        result[name] = summary
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dictionary",type=Path)
    parser.add_argument("--pairs",type=Path,help="Write matched contrasts to a new CSV")
    parser.add_argument("--entry",nargs=2,action="append",required=True,metavar=("FOLDER","VARIANT"))
    args = parser.parse_args()
    print(json.dumps(compare([(Path(f),v) for f,v in args.entry],args.dictionary,args.pairs),indent=2))
