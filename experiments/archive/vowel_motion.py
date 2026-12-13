#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare 40 ms motion at the centres of matched aligned vowels."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from experiments.archive.measure_bend_spectrum import shape
from experiments.archive.pitch_feedback import contour
from experiments.archive.splice_reference import read, vowels


def movement(x,a,b):
    if b-a < .065:
        return None
    centres = round((a+b)*RATE/2)+441*np.arange(-2,3)
    pitch,level = contour(x,centres)
    if not np.isfinite(pitch).all():
        return None
    delta = np.diff(pitch)
    # Total variation in excess of the net displacement measures reversals.
    excess = sum(abs(delta))-abs(pitch[-1]-pitch[0])
    change = np.std(np.diff(shape(x,centres),axis=0),axis=1)
    return max(abs(delta)),excess,abs(pitch[-1]-pitch[0]),max(abs(np.diff(level))),max(change)


def measurements(run, original=False):
    variant = "original" if original else "python"
    result = {}
    for path in sorted((run/"clips").glob(f"*--{variant}.wav")):
        x = read(path)
        grid = run/"audit/grids"/(path.stem+".TextGrid")
        for key,(_,a,b) in vowels(grid):
            result[path.stem.split("--")[0],key] = movement(x,a,b)
    return result


def attack_distances(run):
    """Measure distances in the baseline score, before comparing variants."""
    from experiments.archive.midi_speech import read_tracks
    from experiments.archive.speech import PRELUDE

    result = {}
    for path in sorted(run.glob("*.mid")):
        division,events = read_tracks(path,allow_pitch_wheel=True)
        times = np.array([tick/(2*division)-PRELUDE for tick,command,_,v in events
                          if command&240==144 and v])
        for key,(_,a,b) in vowels(run/"audit/grids"/(path.stem+"--python.TextGrid")):
            result[path.stem,key] = float(abs(times-(a+b)/2).min())
    return result


def reversal_summary(keys,excess):
    """Resample passages together to preserve paired observations within sentences."""
    cases,indices = np.unique([case for case,_ in keys],return_inverse=True)
    counts = np.bincount(indices)
    totals = np.bincount(indices,weights=excess)
    samples = np.random.default_rng(719).integers(len(cases),size=(5000,len(cases)))
    means = totals[samples].sum(1)/counts[samples].sum(1)
    return dict(mean=round(float(excess.mean()),2),passages=len(cases),
                interval=np.percentile(means,[2.5,97.5]).round(2).tolist())


def compare(runs,*,attacks=False):
    data = {"original":measurements(runs[0],True)}
    for run in runs:
        if run.name in data:
            raise ValueError("Duplicate run")
        data[run.name] = measurements(run)
    keys = sorted(set.intersection(*[set(rows) for rows in data.values()]))
    paired = [k for k in keys if all(d[k] is not None for d in data.values())]
    if not paired:
        raise ValueError("No common voiced vowels")
    report = dict(common=len(keys),eligible=len(paired),passages=len({key[0] for key in paired}),
                  columns=["max_step_cents","reversal_cents","net_cents","max_level_db","max_mel_db"])
    if attacks:
        distances = attack_distances(runs[0])
        near = np.array([distances[k]<=.020 for k in paired])
        baseline = np.array([data[runs[0].name][k][1] for k in paired])
    for name,items in data.items():
        x = np.asarray([items[k] for k in paired])
        report[name] = dict(zip(("median","p90"),np.percentile(x,[50,90],axis=0).round(3).tolist()))
        if attacks:
            for label,mask in (("near",near),("far",~near)):
                if mask.any():
                    subset = [k for k,keep in zip(paired,mask,strict=True) if keep]
                    change = reversal_summary(subset,(x[:,1]-baseline)[mask])
                    report[name][label] = dict(count=len(subset),over100=int(sum(x[mask,1]>100)),
                                              mean=round(float(x[mask,1].mean()),2),change=change)
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",nargs="+",type=Path)
    cli.add_argument("--attacks",action="store_true")
    args = cli.parse_args()
    print(json.dumps(compare(args.run,attacks=args.attacks),indent=2))
