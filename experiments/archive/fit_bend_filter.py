#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit a compact transposition-dependent spectral correction on inventory vowels."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from experiments.archive.bend_filter import inputs, prediction
from experiments.archive.book_cases import audit_bank
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.fit_pcm import inventory
from experiments.archive.measure_bend_spectrum import aligned, shape
from experiments.archive.speech import read_voice


def collect(source,folder):
    audit_bank(source,read_voice(source),EXCLUDED)
    cases = {r["id"]:r["track"] for r in inventory(folder)}
    if {p.name.split("--")[0] for p in (folder/"synth/cori").glob("*--inventory.lab")}!=cases.keys():
        raise ValueError("Mismatched inventory")
    for case,labels,bend,ref,a,flat,c,played,b in aligned(source,folder,"inventory"):
        target,neutral,current = shape(ref,a),shape(flat,c),shape(played,b)
        for label,cents,x,y,z in zip(labels,bend,target,neutral,current,strict=True):
            yield cases[case],label,cents,x,y,z


def fit(track,bend,goal,source):
    tracks = sorted(set(track.tolist()))
    if not tracks or set(tracks)&EXCLUDED or min(tracks)<1 or max(tracks)>=100:
        raise ValueError("Expected Frankenstein inventory tracks")
    n,m = source.shape
    shift = inputs(source,bend)
    # A separate intercept and bend slope per band, with one shared
    # coefficient on the spectral derivative. Shrink towards no edit.
    eye = np.eye(m)
    features = np.column_stack((np.tile(eye,(n,1)),
                                (eye*bend[:,None,None]/200).reshape(-1,m),shift.flatten()))
    residual = gaussian_filter1d(goal-source,1.25,axis=1).flatten()
    w = np.ones_like(residual)
    for _ in range(5):
        xt = features.T*w
        beta = np.linalg.solve(xt@features+np.diag([100]*m+[120]*m+[200]),xt@residual)
        w = np.minimum(1.,4./np.maximum(abs(residual-features@beta),1e-6))
    bx = np.rint(beta*100).astype(int).tolist()
    return dict(bias=bx[:m],bend=bx[m:-1],slope=bx[-1],tracks=tracks)


def train(source,folder):
    data = list(collect(source,folder))
    track,labels,bend,goal,neutral,played = map(np.asarray,zip(*data,strict=True))
    valid = track%5==0
    if not valid.any() or valid.all():
        raise ValueError("Missing selection tracks")
    baseline = (goal-played).std(1)
    cost = baseline-(goal-neutral).std(1)
    for label in sorted(set(labels)):
        mask = (labels==label)&(abs(bend)>=100)
        if mask.sum()>=12:
            print(label,mask.sum(),round(cost[mask].mean(),3))
    model = fit(track[~valid],bend[~valid],goal[~valid],played[~valid])
    print(len(track),valid.sum(),model)
    for params in ({"strength":0.},{},model):
        error = goal-played-prediction(played,bend,params)
        print("validation mean",error[valid].std(1).mean(),
              gaussian_filter1d(error[valid],1.25,axis=1).std(1).mean())
    return fit(track,bend,goal,played)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source","folder","output"):
        cli.add_argument(name,type=Path)
    args = cli.parse_args()
    model = train(args.source,args.folder)
    with args.output.open("x") as stream:
        json.dump(model,stream)
