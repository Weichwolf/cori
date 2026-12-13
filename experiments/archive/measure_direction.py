#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure signed pitch steps, including the direction of salient audiobook glides."""

import argparse
import csv
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from experiments.archive.measure_bend_spectrum import vowels
from experiments.archive.pitch_feedback import contour
from experiments.archive.vowel_direction import FRACTIONS


def extract(folder,stem):
    rate,pcm = wavfile.read(folder/"clips"/(stem+".wav"))
    if rate!=RATE or pcm.ndim!=1:
        raise ValueError("Expected mono 44.1 kHz")
    labels = vowels(folder/"grids"/(stem+".TextGrid"))
    times = np.array([t+round((fraction-.5)*duration*RATE)
                      for _,t,duration in labels for fraction in FRACTIONS],dtype=int)
    pitch = contour(pcm,times)[0].reshape(-1,3)
    rows = {i:(p[2]-p[0],p[1]-(p[0]+p[2])/2) for i,p in enumerate(pitch)
            if labels[i][2]>=.045 and np.all(abs(np.diff(p))<350)}
    return [label for label,_,_ in labels],rows


def pairs(folder,name):
    result = {}
    for path in sorted((folder/"clips").glob("*--"+name+".wav")):
        case = path.stem.split("--")[0]
        a,ref = extract(folder,case+"--original")
        b,syn = extract(folder,path.stem)
        for i,j,n in SequenceMatcher(None,a,b,autojunk=False).get_matching_blocks():
            for k in range(n):
                if i+k in ref and j+k in syn:
                    result[case,i+k] = ref[i+k],syn[j+k]
    return result


def compare(entries,report=None):
    runs = [pairs(Path(folder),name) for folder,name in entries]
    shared = sorted(set.intersection(*(set(run) for run in runs)))
    if not shared:
        raise ValueError("No shared voiced vowels")
    book = np.array([runs[0][k][0] for k in shared])
    if report:
        with report.open("w",newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case","vowel_index","book_step_cents","book_arch_cents",
                             *[f"{Path(folder).name}_{term}_cents"
                               for folder,_ in entries for term in ("step","arch")]])
            for k in shared:
                writer.writerow([*k,*runs[0][k][0],*(x for run in runs for x in run[k][1])])
    salient = np.abs(book[:,0])>=80
    print(len(shared),"matched",salient.sum(),"with at least 80 cents movement")
    print("Rising/falling in book",int((book[:,0]>=80).sum()),int((book[:,0]<=-80).sum()))
    print("Median absolute book movement",round(np.median(abs(book[:,0])),2))
    for (folder,name),run in zip(entries,runs,strict=True):
        if not np.array_equal(book,[run[k][0] for k in shared]):
            raise ValueError("Vowel references differ")
        output = np.array([run[k][1] for k in shared])
        correct = book[:,0]*output[:,0]>0
        print(folder,name,"eligible",len(run),"movement",round(np.median(abs(output[:,0])),2),
              "median errors",np.median(abs(output-book),axis=0).round(2),
              "correlation",round(np.corrcoef(output[:,0],book[:,0])[0,1],3),
              "direction",correct[salient].sum(),"rising/falling",
              [int(np.sum(correct&salient&(book[:,0]*sign>0))) for sign in (1,-1)])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry",action="append",nargs=2,required=True)
    parser.add_argument("--csv",type=Path)
    args = parser.parse_args()
    compare(args.entry,args.csv)
