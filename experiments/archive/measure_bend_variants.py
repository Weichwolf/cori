#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare MIDI address changes at fixed timings and fixed phone boundaries."""

import argparse
from pathlib import Path

import numpy as np

from experiments.archive.measure_bend_spectrum import aligned, shape
from experiments.archive.measure_cc2 import paired
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, read_voice
from experiments.archive.splice_reference import read


def verify(bank,source,variant):
    units = bank["units"]
    mapping = {u["file"]:units[u["variant"][0]]["file"] for u in units if "variant" in u}
    cases = {p.stem for p in source.glob("*.mid")}
    if not cases or cases!={p.stem for p in variant.glob("*.mid")}:
        raise ValueError("Expected matching cases")
    switches = {}
    attacks = 0
    for case in sorted(cases):
        before,after = [performance(folder/(case+".mid"),bank,PRELUDE)
                        for folder in (source,variant)]
        switches[case] = []
        for event in after["events"]:
            attacks += 1
            if event["file"] in mapping:
                switches[case].append((event["at"],event["at"]+event["frames"]))
                event["file"] = mapping[event["file"]]
        if before!=after:
            raise ValueError(f"Unexpected change in playback for {case}")
    print(sum(map(len,switches.values())),"switches in",attacks,"attacks")
    return switches


def compare(directory,source,variant):
    switches = verify(read_voice(directory),source,variant)
    paired(source/"audit/result/words.csv",variant/"fixed/words.csv",set(switches))
    rows = []
    for case,_,bend,ref,a,_,_,_,b in aligned(directory,source,"python"):
        target = shape(ref,a)
        x = read(source/"clips"/(case+"--python.wav"))
        y = read(variant/"clips"/(case+"--python.wav"))
        affected = [any(start<=t<end for start,end in switches[case]) for t in b]
        rows.extend(zip(affected,bend,(shape(x,b)-target).std(1),(shape(y,b)-target).std(1),strict=True))
    selected,bend,before,after = np.array(rows).T
    for name,mask in (("all",selected>=0),("selected",selected>0),
                      ("down",(selected>0)&(bend<0)),("up",(selected>0)&(bend>=0))):
        if mask.any():
            change = after[mask]-before[mask]
            print(name,len(change),"mean change",change.mean(),"improved",sum(change<0))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("bank","source","variant"):
        cli.add_argument(key,type=Path)
    args = cli.parse_args()
    compare(args.bank,args.source,args.variant)
