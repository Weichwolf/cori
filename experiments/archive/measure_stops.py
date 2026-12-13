#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure high-frequency activity during aligned word-initial stop consonants."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

from experiments.archive.bank import RATE
from inference.frontend.text import WORD, VOWELS, phone
from training.corpus.alignment_io import read_tier
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, read_voice
from experiments.archive.stop_usage import STOPS


def activity(signal, high, start, release, end):
    """Count 5 ms windows above a vowel-relative threshold, not literal VOT."""
    first,stop,last = (round(t*RATE) for t in (start,release,end))
    centre = (stop+last)//2
    half = min(round(.016*RATE),(last-stop)//2)
    step = round(.005*RATE)
    count = (stop-first)//step
    if not count or half<1:
        raise ValueError("Empty consonant or vowel interval")
    power = np.mean(signal[centre-half:centre+half].astype(float)**2)
    bins = high[stop-count*step:stop].reshape(count,step)
    db = 10*np.log10((np.mean(bins**2,axis=1)+1)/(power+1))
    return int(np.count_nonzero(db>-30))*5


def collect(folder,variant,bank=None):
    result = {}
    sos = butter(4,2300,fs=RATE,btype="highpass",output="sos")
    releases = {u["file"] for u in bank["units"] if u.get("aspirated")} if bank else set()
    for path in sorted((folder/"clips").glob(f"*--{variant}.wav")):
        case = path.stem.split("--")[0]
        rate,pcm = wavfile.read(path)
        if rate!=RATE or pcm.ndim!=1 or pcm.dtype!=np.int16:
            raise ValueError("Expected mono 44.1 kHz PCM16")
        high = sosfilt(sos,pcm)
        grid = folder/"grids"/(path.stem+".TextGrid")
        sounds = read_tier(grid,"phones")
        words = [(a,b,w) for a,b,w in read_tier(grid,"words") if WORD.fullmatch(w)]
        attacks = []
        if releases:
            midi = folder/"midi"/(path.stem+".mid")
            score = performance(midi if midi.exists() else folder/(case+".mid"),bank,PRELUDE)
            attacks = [e["at"]/RATE for e in score["events"] if e["file"] in releases]
        for i,(a,b,w) in enumerate(words):
            group = [(l,r,p) for l,r,p in sounds if a<=(l+r)/2<b]
            if len(group)<2:
                continue
            l,r,p = group[0]
            _,end,q = group[1]
            if phone(p) not in STOPS or not phone(q) or phone(q)[0] not in VOWELS:
                continue
            if bank is None and "ʰ" not in p:
                continue
            use = any(l-.02 <= t <= r+.01 for t in attacks)
            result[case,i,w,phone(p)] = (activity(pcm,high,l,r,end),use)
    return result


def compare(entries):
    sets = [collect(entries[0][0],"original")]
    names = ["original"]
    for folder,variant,directory in entries:
        sets.append(collect(folder,variant,read_voice(directory)))
        names.append(directory.name)
    if len(set(names))!=len(names):
        raise ValueError("Expected different banks")
    keys = sorted(set.intersection(*(set(data) for data in sets)))
    rows = []
    for key in keys:
        row = dict(zip(("case","index","word","stop"),key,strict=True))
        for name,data in zip(names,sets,strict=True):
            row[name] = data[key][0]
            if name != "original":
                row[name+"_alternate"] = data[key][1]
        rows.append(row)
    if not rows:
        raise ValueError("No matching initial stops")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry",nargs=3,action="append",required=True,metavar=("FOLDER","VARIANT","BANK"))
    parser.add_argument("--csv",type=Path)
    args = parser.parse_args()
    entries = [(Path(f),v,Path(b)) for f,v,b in args.entry]
    rows = compare(entries)
    if args.csv:
        with args.csv.open("x",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    summary = {}
    for _,_,bank in entries:
        values = [r[bank.name] for r in rows]
        summary[bank.name] = dict(count=len(rows),alternates=sum(r[bank.name+"_alternate"] for r in rows),
                                  mean_ms=float(np.mean(values)),
                                  mae_ms=float(np.mean([abs(r["original"]-r[bank.name]) for r in rows])))
    print(json.dumps(summary,indent=2))
