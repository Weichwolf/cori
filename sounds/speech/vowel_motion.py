#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare 40 ms motion at the centres of matched aligned vowels."""

import argparse
import json
from pathlib import Path

import numpy as np

from bank import RATE
from measure_bend_spectrum import shape
from pitch_feedback import contour
from splice_reference import read, vowels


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


def compare(runs):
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
    for name,items in data.items():
        x = np.asarray([items[k] for k in paired])
        report[name] = dict(zip(("median","p90"),np.percentile(x,[50,90],axis=0).round(3).tolist()))
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",nargs="+",type=Path)
    print(json.dumps(compare(cli.parse_args().run),indent=2))
