#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare pitch reversals at corresponding Note Ons without a reference recording."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from experiments.archive.midi_speech import performance
from experiments.archive.pitch_feedback import contour
from experiments.archive.speech import PRELUDE, read_voice
from experiments.archive.splice_reference import read


def excess(pitch):
    steps = np.diff(pitch,axis=-1)
    return abs(steps).sum(axis=-1)-abs(pitch[...,4]-pitch[...,0])


def measure(bank,run):
    rows = {}
    for path in sorted(run.glob("*.mid")):
        events = performance(path,bank,PRELUDE)["events"]
        audio = run/"replay.wav" if path.name=='experiments.archive.speech.mid' else run/"clips"/(path.stem+"--python.wav")
        x = read(audio)
        for first in range(0,len(events),32):
            group = events[first:first+32]
            centres = np.array([e["at"] for e in group])
            frames = centres[:,None]+441*np.arange(-2,3)
            pitch,_ = contour(x,frames.ravel())
            turns = excess(pitch.reshape(-1,5))
            for j,(event,value) in enumerate(zip(group,turns,strict=True)):
                t = event["at"]
                valid = min(t,len(x)-t)>=.032*RATE and np.isfinite(value)
                rows[path.stem,first+j,event["file"]] = (t,value if valid else None)
    return rows


def compare(directory,runs):
    bank = read_voice(directory)
    data = [measure(bank,run) for run in runs]
    if not data or not data[0] or any(row.keys()!=data[0].keys() for row in data):
        raise ValueError("Expected identical sample sequences")
    keys = [k for k in data[0] if all(row[k][1] is not None for row in data)]
    if not keys:
        raise ValueError("No common voiced attacks")
    results = []
    for run,row in zip(runs,data,strict=True):
        values = np.array([row[k][1] for k in keys])
        worst = []
        for i in np.argsort(-values)[:5]:
            k = keys[i]
            worst.append([k[0],k[1],round(row[k][0]/RATE,4),round(float(values[i]),2)])
        results.append(dict(run=run.name,mean=round(float(values.mean()),2),
                            p90=round(float(np.percentile(values,90)),2),
                            over100=int(sum(values>100)),worst=worst))
    return dict(attacks=len(data[0]),voiced=len(keys),results=results)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank",type=Path)
    cli.add_argument("runs",nargs="+",type=Path)
    args = cli.parse_args()
    print(json.dumps(compare(args.bank,args.runs),indent=2))
