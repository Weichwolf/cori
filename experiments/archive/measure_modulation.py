#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare band envelope modulation inside long takes and complete spoken words."""

import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

from experiments.archive.bank import RATE
from training.corpus.alignment_io import load_pcm
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import pcm_file, read_voice

BANDS = ((90,900),(900,3000),(3000,8000))
LIMITS = (10,30,60,100,150)


@lru_cache(maxsize=12)
def band_filter(rate,band):
    return butter(3,band,fs=rate,btype="bandpass",output="sos")


def modulation(signal,rate):
    """Measure RMS dB modulation over 100 ms windows centred on the segment."""
    step = round(.002*rate)
    n = 50*step
    start = (len(signal)-n)//2
    if start<0:
        raise ValueError("A modulation window requires at least 100 ms")
    kernel = np.hanning(50)
    result = []
    for band in BANDS:
        sos = band_filter(rate,band)
        part = sosfiltfilt(sos,signal)[start:start+n]
        power = np.mean(part.reshape(50,step)**2,axis=1)
        levels = 10*np.log10(power+max(1e-12,power.max()*1e-4))
        centred = levels-np.average(levels,weights=kernel)
        spec = 2*abs(np.fft.rfft(kernel*centred))**2/(len(kernel)*(kernel@kernel))
        hz = np.fft.rfftfreq(50,step/rate)
        result.append([np.sqrt(spec[(hz>=a)&(hz<b)].sum()) for a,b in zip(LIMITS,LIMITS[1:])])
    return np.array(result)


def takes(corpus,bank):
    cache = {}
    for unit in read_voice(bank)["units"]:
        if unit["track"] in RESERVED:
            raise ValueError("Expected inventory only")
        duration = unit["stop"]-unit["start"]
        if (unit.get("loop") or unit.get("inhale") or len(unit["phones"])<3
                or duration<.14*RATE or unit["source_stop"]-unit["source_start"]!=duration):
            continue
        rate = unit.get("storage_rate",RATE)
        original = load_pcm(corpus/"decoded",unit["track"],cache)
        x = original[unit["source_start"]:unit["source_stop"]]
        y = np.asarray(pcm_file(bank,unit["file"],raw=True))
        y = y[round(unit["start"]*rate/RATE):round(unit["stop"]*rate/RATE)]
        yield modulation(x/32768.,RATE),modulation(y/32768.,rate)


def words(run):
    paths = {}
    with (run/"result/words.csv").open() as stream:
        for row in csv.DictReader(stream):
            pair = []
            for kind,name in (("original","original"),("generated",row["variant"])):
                key = row["case"],name
                if key not in paths:
                    rate,signal = wavfile.read(run/"clips"/("--".join(key)+".wav"))
                    if rate!=RATE or signal.ndim!=1:
                        raise ValueError("Expected mono bank rate")
                    paths[key] = signal
                a,b = [round(float(row[kind+"_"+k])*RATE) for k in ("start","end")]
                pair.append(paths[key][a:b])
            if min(map(len,pair))>=.14*RATE:
                key = row["case"],int(row["index"]),row["word"]
                yield key,tuple(modulation(x/32768.,RATE) for x in pair)


def report(rows):
    data = np.array(list(rows))
    if not len(data):
        raise ValueError("No long pairs")
    print(len(data),"pairs, modulation RMS dB, reference / generated / paired absolute error")
    for x in (data[:,0],data[:,1],abs(data[:,1]-data[:,0])):
        print(np.median(x,axis=0).round(2))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--takes",nargs=2,type=Path)
    cli.add_argument("--run",type=Path,action="append",default=[])
    args = cli.parse_args()
    if args.takes:
        report(takes(*args.takes))
    if args.run:
        studies = [dict(words(run)) for run in args.run]
        shared = sorted(set.intersection(*(set(study) for study in studies)))
        for run,study in zip(args.run,studies,strict=True):
            if any(not np.array_equal(study[k][0],studies[0][k][0]) for k in shared):
                raise ValueError("Different reference word boundaries")
            print(run)
            report(study[k] for k in shared)
