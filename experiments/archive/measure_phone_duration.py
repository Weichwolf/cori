#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare phone durations inside words with the same aligned pronunciation."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from inference.frontend.text import SILENCE, VOWELS, phone
from training.corpus.alignment_io import read_tier


def segments(grid):
    return [(round((a+b)*500),phone(p),round((b-a)*1000))
            for a,b,p in read_tier(grid,"phones")]


def within(seq,row,side):
    start,end = [round(float(row[side+"_"+key])*1000) for key in ("start","end")]
    return [(p,t) for mid,p,t in seq if start<=mid<end and p!=SILENCE]


def aligned(folder):
    grids = {}
    result = {}
    with (folder/"result/words.csv").open() as stream:
        for row in csv.DictReader(stream):
            case = row["case"]
            if case not in grids:
                grids[case] = [segments(folder/"grids"/f"{case}--{variant}.TextGrid")
                               for variant in ("original",row["variant"])]
            key = case,int(row["index"]),row["word"]
            if key in result:
                raise ValueError("Expected one variant per folder")
            result[key] = tuple(within(seq,row,side) for seq,side in
                                zip(grids[case],("original","generated"),strict=True))
    return result


def compare(runs):
    groups = defaultdict(list)
    count = 0
    for key,(ref,_) in runs[0].items():
        if any(run[key][0]!=ref for run in runs[1:]):
            raise ValueError("Different reference intervals")
        generated = [run[key][1] for run in runs]
        labels = [p for p,_ in ref]
        if not all(labels) or not labels or any([p for p,_ in seq]!=labels for seq in generated):
            continue
        count += 1
        for i,(p,duration) in enumerate(ref):
            delta = [seq[i][1]-duration for seq in generated]
            role = "schwa" if p=="ə" else "vowel" if p[0] in VOWELS else "consonant"
            groups[role].append(delta)
            groups[p].append(delta)
    return count,groups


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",type=Path,nargs="+")
    args = parser.parse_args()
    runs = [aligned(folder) for folder in args.folders]
    if not runs[0] or any(run.keys()!=runs[0].keys() for run in runs[1:]):
        raise ValueError("Expected identical word lists")
    count,groups = compare(runs)
    print(count,"of",len(runs[0]),"words with matching phones")
    print("phone count bias_ms mean_absolute_ms in folder order")
    for p,values in sorted(groups.items(),key=lambda item:-len(item[1])):
        if len(values)>=20:
            print(p,len(values),np.mean(values,axis=0).round(2),np.mean(np.abs(values),axis=0).round(2))
