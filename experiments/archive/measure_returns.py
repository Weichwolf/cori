#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Locate impulse candidates and quantify curvature at actual MIDI loop returns."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from experiments.evaluation.compare_book import audio
from experiments.archive.intonation import PHASE_ONE, wheel_phase
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, read_voice


def markers(score, units):
    """Locate source boundaries after integrating all pitch wheel events."""
    clocks = {}
    for event in score["events"]:
        file = event["file"]
        unit = units[file]
        rate = unit.get("storage_rate",RATE)
        if rate not in clocks:
            clocks[rate] = wheel_phase(score,rate)
        t = event["at"]
        phase = clocks[rate][t:t+event["frames"]]-clocks[rate][t]
        yield t,"on",file
        if "loop" in event:
            yield t+event["gate"],"gate",file
            a,b = event["loop"]
            for k in range(b,int(phase[-1]//PHASE_ONE)+1,b-a):
                yield t+int(np.searchsorted(phase,k*PHASE_ONE)),"loop",file
        else:
            stop = round(unit["frames"]*rate/RATE)*PHASE_ONE
            yield t+int(np.searchsorted(phase,stop)),"end",file


def measure(directory, run, variant, csv_path=None):
    bank = read_voice(directory)
    units = {u["file"]:u for u in bank["units"]}
    report = json.loads((run/"result/comparison.json").read_bytes())
    peaks = []
    returns = []
    for key,summary in report.items():
        case,label = key.split("--")
        if label!=variant:
            continue
        midi = run/"midi"/(key+".mid")
        score = performance(midi if midi.exists() else run/(case+".mid"),bank,PRELUDE)
        positions = list(markers(score,units))
        for peak in summary["isolated_impulses"]["generated"]:
            if peak["repeats_at_voice_period"]:
                continue
            t = round(peak["time_seconds"]*RATE)
            distance,kind,file = min((abs(t-f),k,u) for f,k,u in positions)
            peaks.append(dict(case=case,**peak,nearest=kind,file=file,distance_frames=distance))
        signal = audio(run/"clips"/(key+".wav"))
        curvature = np.abs(np.diff(signal,n=2))
        # A 0.25 ms neighbourhood covers the eight interpolation taps.
        # Compare with the strongest local change over the surrounding 4 ms.
        half = round(.000125*RATE)
        width = round(.002*RATE)
        for t,kind,file in positions:
            if kind!="loop" or t<=width or t+width>=len(signal):
                continue
            c = t-1
            window = curvature[c-width:c+width+1]
            if np.max(window)<.001:
                continue
            peak = np.max(curvature[c-half:c+half+1])
            returns.append((peak,np.max(window),np.sqrt(np.mean(window**2))))
    if not returns:
        raise ValueError("No audible loop returns")
    if csv_path and peaks:
        with csv_path.open("x",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=peaks[0].keys())
            writer.writeheader()
            writer.writerows(peaks)
    values = np.asarray(returns)
    return dict(candidates=len(peaks),
                within_half_ms=sum(p["distance_frames"]<=.0005*RATE for p in peaks),
                near_wrap=sum(p["distance_frames"]<=.0005*RATE and p["nearest"]=="loop" for p in peaks),
                returns=len(returns),percentiles=[50,90,99],
                curvature=np.percentile(values,[50,90,99],axis=0).round(6).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("run",type=Path)
    parser.add_argument("variant")
    parser.add_argument("--csv",type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.directory,args.run,args.variant,args.csv)))
