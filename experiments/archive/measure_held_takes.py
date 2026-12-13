#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Locate intact replacement nuclei on the generated MIDI clock and compare words."""

import argparse
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from experiments.archive.intonation import PHASE_ONE, wheel_phase
from experiments.archive.measure_phrase_register import readings
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, read_voice


def compare(directory,run,baseline):
    bank = read_voice(directory)
    units = {u["file"]:u for u in bank["units"]}
    old,new = readings(baseline),readings(run)
    matched = set()
    used = []
    loops = 0
    for case in sorted({k for k,_ in new}):
        midi = run/(case+".mid")
        if not midi.exists():
            midi, = (run/"midi").glob(case+"--*.mid")
        score = performance(midi,bank,PRELUDE)
        clocks = {}
        for event in score["events"]:
            u = units[event["file"]]
            loops += int("loop" in event)
            if not u.get("held_take"):
                continue
            used.append(u["file"])
            rate = event.get("storage_rate",RATE)
            if rate not in clocks:
                clocks[rate] = wheel_phase(score,rate)
            phase = clocks[rate]
            target = phase[event["at"]]+(u["start"]+u["anchors"][0])*PHASE_ONE*rate//RATE
            centre = np.searchsorted(phase,target)/RATE
            for key,row in new.items():
                if key[0]==case and float(row["generated_start"])<=centre<float(row["generated_end"]):
                    if key in old and row["word"]==old[key]["word"]:
                        matched.add(key)
                    break
    print(len(used),"intact notes",len(set(used)),"distinct",loops,"looped notes")
    print(len(matched),"matched words",*[new[k]["word"] for k in sorted(matched)])
    for metric in ("duration_difference_ms","spectral_distance_db","pitch_error_cents"):
        values = [[abs(float(d[k][metric])) for d in (old,new)] for k in sorted(matched)
                  if old[k][metric] and new[k][metric]]
        if values:
            x = np.array(values)
            print(metric,len(x),"mean",x.mean(axis=0).round(3),"median",np.median(x,axis=0).round(3))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("bank","run","baseline"):
        cli.add_argument(arg,type=Path)
    args = cli.parse_args()
    compare(args.bank,args.run,args.baseline)
