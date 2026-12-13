#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure vowel pitch and primary stress contrasts on shared aligned words."""

import argparse
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.lexical_stress import load
from experiments.archive.pitch_feedback import contour
from experiments.archive.splice_reference import read, vowels


def centres(run,variant):
    result = {}
    for path in sorted((run/"clips").glob(f"*--{variant}.wav")):
        pcm = read(path)
        grid = run/"audit/grids"/(path.stem+".TextGrid")
        points = [(k,round((a+b)*RATE/2)) for k,(_,a,b) in vowels(grid) if b-a>=.035]
        if not points:
            continue
        keys,times = zip(*points)
        cents = contour(pcm,times)[0]
        for key,value in zip(keys,cents,strict=True):
            if abs(value)<800:
                result[path.stem.split("--")[0],key] = value
    return result


def contrasts(data,stress):
    common = set.intersection(*(set(rows) for rows in data))
    words = {}
    for case,(i,word,labels,j) in sorted(common):
        primary = stress.get((word,len(labels)))
        if primary is None:
            continue
        group = words.setdefault((case,i,word,labels,primary),{})
        group[j] = np.array([rows[case,(i,word,labels,j)] for rows in data])
    for (_,_,_,labels,primary),group in words.items():
        if len(group)==len(labels) and len(labels)>1:
            yield group[primary]-np.mean([x for j,x in group.items() if j!=primary],axis=0)


def paired_interval(values,cases):
    """Resample whole passages, preserving word and vowel dependencies."""
    x = np.asarray(values)
    errors = abs(x[:,1:]-x[:,:1])
    delta = errors[:,1:]-errors[:,:1]
    labels,index,counts = np.unique(cases,return_inverse=True,return_counts=True)
    sums = np.zeros((len(labels),delta.shape[1]))
    np.add.at(sums,index,delta)
    draws = np.random.default_rng(611).integers(len(labels),size=(5000,len(labels)))
    means = sums[draws].sum(1)/counts[draws].sum(1)[:,None]
    return np.percentile(means,[2.5,97.5],axis=0)


def compare(bank,runs):
    paths = sorted(p.name for p in runs[0].glob("*.mid"))
    if not paths or any(sorted(p.name for p in r.glob("*.mid"))!=paths for r in runs):
        raise ValueError("Expected matching MIDI cases")
    data = [centres(runs[0],"original"),*(centres(r,"python") for r in runs)]
    common = sorted(set.intersection(*(set(rows) for rows in data)))
    values = [[rows[k] for rows in data] for k in common]
    stress = list(contrasts(data,load(bank/"stress.dict")))
    if values and len(runs)>1:
        interval = paired_interval(values,[case for case,_ in common])
        print("Vowel MAE change vs first render, 95% passage bootstrap",interval.round(1))
    for name,group in (("vowels",values),("primary minus other",stress)):
        if group:
            x = np.asarray(group)
            print(name,len(x),"mean",x.mean(0).round(1),"SD",x.std(0).round(1),
                  "MAE",abs(x[:,1:]-x[:,:1]).mean(0).round(1))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank",type=Path)
    cli.add_argument("runs",type=Path,nargs="+")
    args = cli.parse_args()
    compare(args.bank,args.runs)
