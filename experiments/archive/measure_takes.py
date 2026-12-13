#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Count changes of source recording inside aligned words after MIDI playback."""

import argparse
from collections import Counter
import csv
from itertools import groupby
from pathlib import Path

from experiments.archive.bank import RATE
from inference.frontend.text import SILENCE, VOWELS
from experiments.archive.intonation import PHASE_ONE, wheel_phase
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, read_voice
import numpy as np


def cuts(score,units):
    """Locate the incoming phone centre in output time including pitch bends."""
    phases = {}
    for before,after in zip(score["events"],score["events"][1:]):
        left,right = units[before["file"]],units[after["file"]]
        a,b = left["phones"][-1],right["phones"][0]
        if SILENCE in (a,b):
            continue
        if left["track"]==right["track"] and left["source_stop"]==right["source_start"]:
            continue
        at = after["at"]
        if score.get("bend_range"):
            rate = after.get("storage_rate",RATE)
            if rate not in phases:
                phases[rate] = wheel_phase(score,rate)
            phase = phases[rate]
            centre = int(np.searchsorted(phase,phase[at]+right["start"]*PHASE_ONE*rate//RATE))
        else:
            centre = at+right["start"]
        yield centre/RATE,a,b


def measure(folder,directory):
    bank = read_voice(directory)
    units = {u["file"]:u for u in bank["units"]}
    counts = Counter()
    with (folder/"result/words.csv").open() as stream:
        for case,group in groupby(csv.DictReader(stream),key=lambda row:row["case"]):
            words = list(group)
            path = folder/"midi"/f"{case}--{words[0]['variant']}.mid"
            score = performance(path if path.exists() else folder/(case+".mid"),bank,PRELUDE)
            counts["attacks"] += len(score["events"])
            points = list(cuts(score,units))
            counts["cuts"] += len(points)
            counts["borrowed"] += sum(a!=b for _,a,b in points)
            counts["words"] += len(words)
            for row in words:
                lo,hi = float(row["generated_start"]),float(row["generated_end"])
                inside = [b for t,_,b in points if lo<=t<hi]
                counts["internal"] += len(inside)
                counts["vowels"] += sum(p[0] in VOWELS for p in inside)
                counts["unbroken"] += int(not inside)
    return counts


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry",nargs=2,type=Path,action="append",required=True)
    for folder,directory in parser.parse_args().entry:
        print(directory.name,dict(measure(folder,directory)))
