#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Pair CPU renders at fixed boundaries for a CC2-only experiment."""

import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.archive.breath import cc_tables
from experiments.archive.midi_speech import read_tracks


def verify(source,variant,contrast):
    table = cc_tables(8,contrast)[2]
    cases = sorted(p.name for p in source.glob("*.mid"))
    if not cases or cases!=sorted(p.name for p in variant.glob("*.mid")):
        raise ValueError("Expected the same MIDI cases")
    changes = 0
    for case in cases:
        ppq,events = read_tracks(source/case,allow_pitch_wheel=True)
        scaled = [(t,c,a,table[b] if c&240==176 and a==2 else b) for t,c,a,b in events]
        if read_tracks(variant/case,allow_pitch_wheel=True)!=(ppq,scaled):
            raise ValueError(f"Unexpected MIDI change in {case}")
        changes += sum(x!=y for x,y in zip(events,scaled,strict=True))
    return {Path(name).stem for name in cases},changes


def paired(source,variant,cases):
    def load(path):
        with path.open() as stream:
            return list(csv.DictReader(stream))
    a,b = load(source),load(variant)
    keys = ("case","index","word","original_start","original_end","generated_start","generated_end")
    if {r["case"] for r in a}!=cases or any(x[k]!=y[k] for x,y in zip(a,b,strict=True) for k in keys):
        raise ValueError("Expected identical word boundaries")
    labels = sorted(cases)
    samples = np.random.default_rng(611).integers(len(labels),size=(5000,len(labels)))
    print(len(a),"words in",len(labels),"passages")
    for field in ("onset_level_error_db","body_level_error_db","release_level_error_db","spectral_distance_db"):
        delta = np.array([abs(float(y[field]))-abs(float(x[field])) for x,y in zip(a,b,strict=True)])
        means = np.array([delta[[r["case"]==c for r in a]].mean() for c in labels])
        interval = np.quantile(means[samples].mean(1),[.025,.975])
        print(field,"word mean",delta.mean(),"passages improved",sum(means<0),
              "passage mean",means.mean(),"bootstrap interval",interval)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("variant",type=Path)
    cli.add_argument("contrast",type=int)
    args = cli.parse_args()
    cases,changes = verify(args.source,args.variant,args.contrast)
    print(changes,"changed CC2 values")
    paired(args.source/"audit/result/words.csv",args.variant/"fixed/words.csv",cases)
