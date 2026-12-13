#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Isolate spectral changes with fixed MIDI timing and word boundaries."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from experiments.archive.measure_bend_spectrum import aligned, shape
from experiments.archive.measure_cc2 import paired
from experiments.archive.midi_speech import read_tracks


def verify(source,variant,settings):
    cases = sorted(p.name for p in source.glob("*.mid"))
    if not cases or cases!=sorted(p.name for p in variant.glob("*.mid")):
        raise ValueError("Expected the same cases")
    changes = {2:0,53:0,80:0,81:0}
    for case in cases:
        ppq,a = read_tracks(source/case,allow_pitch_wheel=True)
        ticks,b = read_tracks(variant/case,allow_pitch_wheel=True)
        pending = iter(a)
        controls = list(settings)
        release = None
        wet = False
        for event in b:
            t,command,cc,value = event
            if command&240==176 and cc in (80,81):
                if wet or (release is not None and (t-release)/(2*ticks)<.0299):
                    raise ValueError(f"Audible filter edit in {case}")
                controls[cc-80] = value
                changes[cc] += 1
                continue
            old = next(pending,None)
            if not old or old[:3]!=event[:3]:
                raise ValueError(f"Changed MIDI structure in {case}")
            if command&240==176 and cc==53:
                if wet and not value:
                    release = t
                wet = bool(value)
            if event!=old:
                if command&240!=176 or cc not in (2,53):
                    raise ValueError(f"Unexpected MIDI change in {case}")
                changes[cc] += 1
        if ppq!=ticks or next(pending,None) or wet or controls!=list(settings):
            raise ValueError(f"Missing event or filter reset in {case}")
    return {Path(name).stem for name in cases},changes


def compare(bank,source,variant):
    from experiments.archive.speech import read_voice
    cases,counts = verify(source,variant,read_voice(bank)["parallel_bp12"])
    print("CC edits",counts)
    paired(source/"audit/result/words.csv",variant/"fixed/words.csv",cases)
    rows = []
    for case,_,bend,ref,a,_,_,_,b in aligned(bank,source,"python"):
        if not case.startswith("06-"):
            raise ValueError("Expected chapter 6 development")
        target = shape(ref,a)
        result = [np.asarray(bend)]
        for run in (source,variant):
            rate,x = wavfile.read(run/"clips"/(case+"--python.wav"))
            if rate!=RATE or x.ndim!=1:
                raise ValueError("Expected 44.1 kHz mono")
            result.append((shape(x,b)-target).std(1))
        rows.append(np.stack(result))
    bend,before,after = np.hstack(rows)
    for name,mask in (("all",np.isfinite(bend)),("down",bend<=-100),
                      ("centre",abs(bend)<50),("up",bend>=100)):
        if mask.any():
            change = after[mask]-before[mask]
            print(name,len(change),"median",np.median(before[mask]),np.median(after[mask]),
                  "mean change",change.mean(),"improved",sum(change<0),"worse",sum(change>0))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("bank","source","variant"):
        cli.add_argument(key,type=Path)
    args = cli.parse_args()
    compare(args.bank,args.source,args.variant)
