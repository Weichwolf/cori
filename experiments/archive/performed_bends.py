#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Learn the bend distribution at each stored sample position from final MIDI."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from experiments.archive.calibrate_voice import select
from experiments.archive.expressive_midi import HOP
from experiments.archive.intonation import increment, PHASE_ONE
from experiments.archive.midi_speech import play_notes
from experiments.archive.sample_onsets import WHEEL_CENTER
from experiments.archive.speech import read_voice, Voice, compile_voice
from inference.frontend.lexicon import read_lexicon


def clock(score):
    """Return cumulative full-rate source positions at wheel changes."""
    ticks,bends = np.asarray([(0,0),*score["wheel"]]).T
    steps = bends*score["bend_range"]/WHEEL_CENTER
    rates = np.array([increment(float(v)) for v in steps])/PHASE_ONE
    phase = np.r_[0,np.cumsum(np.diff(ticks)*rates[:-1])]
    return ticks,phase,rates,steps*100


def profile(timeline,start,frames):
    ticks,phase,rates,cents = timeline
    j = np.searchsorted(ticks,start,side="right")-1
    origin = phase[j]+(start-ticks[j])*rates[j]
    grid = origin+np.arange(0,frames,HOP)
    return cents[np.searchsorted(phase,grid,side="right")-1]


def collect(batch):
    directory,rows = batch
    bank = read_voice(directory)
    voice = Voice(bank,read_lexicon(directory/"pronunciation.dict"))
    units = {u["file"]:u for u in bank["units"]}
    stats = defaultdict(list)
    for row in rows:
        compiled = compile_voice(row["text"],voice,directory)
        score = play_notes(compiled["messages"],bank)
        timeline = clock(score)
        for event in score["events"]:
            path = event["file"]
            unit = units[path]
            if unit.get("inhale") or "loop" in unit:
                continue
            stats[path].append(profile(timeline,event["at"],unit["frames"]).astype(np.float32))
    return stats


def train(corpus,directory,count,jobs):
    bank = read_voice(directory)
    known = read_lexicon(directory/"pronunciation.dict").keys() | bank["observed_pronunciations"].keys()
    rows = list(select(json.loads((corpus/"clips.json").read_bytes()),known,count))
    if not rows:
        raise ValueError("No training passages")
    totals = defaultdict(list)
    print(len(rows),"inventory clips",flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for stats in pool.map(collect,[(directory,rows[i::jobs]) for i in range(jobs)]):
            for path,values in stats.items():
                totals[path].extend(values)
    print(len(totals),"one-shots",sum(map(len,totals.values())),"attacks",flush=True)
    return {k:np.stack(v) for k,v in totals.items()}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","bank","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--count",type=int,default=20)
    parser.add_argument("--jobs",type=int,default=4)
    args = parser.parse_args()
    if args.output.exists() or args.jobs<1:
        parser.error("Expected a new output and positive job count")
    data = train(args.corpus,args.bank,args.count,args.jobs)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream,**data)
