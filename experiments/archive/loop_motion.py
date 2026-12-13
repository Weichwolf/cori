#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Select sustain loop headers by comparing repeated notes to recorded vowel motion."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from experiments.archive.bank import RATE
from experiments.archive.book_cases import audit_bank
from training.corpus.alignment_io import load_pcm
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import pcm_file, read_voice
from experiments.archive.vowel_loop import extend, loop_fields

HOP = round(.004*RATE)
WIDTH = round(.006*RATE)
WINDOW = np.hanning(2*WIDTH)
BINS = np.searchsorted(np.fft.rfftfreq(len(WINDOW),1/RATE), [90,450,1000,2000,3500,7000])


def profile(x,times):
    frames = x[times[:,None]+np.arange(-WIDTH,WIDTH)]*WINDOW
    power = abs(np.fft.rfft(frames)/WIDTH)**2
    return 10*np.log10(1+np.add.reduceat(power,BINS,axis=1)[:,:-1])


def motion(x):
    """Typical envelope change over several lags, with emphasis on lower harmonics."""
    return np.array([np.median(abs(x[k:]-x[:-k]),axis=0) for k in (1,2,3,4)])


def options(pcm,unit):
    yield tuple(unit["loop"])
    crossing = np.flatnonzero((pcm[:-1]<=0)&(pcm[1:]>0))+1
    interior = crossing[(crossing>=unit["start"]+WIDTH)&(crossing<=unit["stop"]-WIDTH)]
    for j,b in enumerate(interior):
        if b<unit["loop"][1]:
            continue
        for a in interior[:j]:
            if b-a<.009*RATE or [a,b]==unit["loop"]:
                continue
            try:
                loop_fields(int(a),int(b),len(pcm))
            except ValueError:
                continue
            yield int(a),int(b)


def choose(pcm,unit,raw):
    times = np.arange(WIDTH,len(raw)-WIDTH+1,HOP)
    target = motion(profile(raw,times))
    centre = np.median(profile(pcm,times+unit["start"]),axis=0)
    scores = []
    half = WIDTH//2
    for a,b in options(pcm,unit):
        x,y = (pcm[t-half:t+half].astype(float) for t in (a,b))
        mismatch = ((x-y)@(x-y))/(x@x+y@y+1)
        if scores and mismatch>.14:
            continue
        # Evaluate different phases of the held note, including the wrap.
        grid = b+np.arange(20)*HOP
        sound = extend(pcm,(a,b),grid[-1]+WIDTH)
        levels = profile(sound,grid)
        drift = np.mean(abs(np.median(levels,axis=0)-centre))
        change = np.mean(abs(motion(levels)-target))
        loss = change+.15*drift+4*mismatch+.5*HOP/(b-a)
        scores.append((loss,(a,b)))
    return scores[0],min(scores)


def build(corpus,source,output):
    audit_bank(source,read_voice(source),RESERVED)
    data = json.loads((source/'bank.json').read_bytes())
    cache,results = {},[]
    for unit in data["units"]:
        if not unit.get("loop") or not unit.get("nucleus"):
            continue
        original = load_pcm(corpus/"decoded",unit["track"],cache)
        raw = original[unit["source_start"]:unit["source_stop"]]
        if len(raw)!=unit["stop"]-unit["start"] or len(raw)<2*WIDTH+5*HOP:
            raise ValueError("Expected an unretimed vowel nucleus")
        pcm = np.asarray(pcm_file(source,unit["file"],raw=True))
        before,after = choose(pcm,unit,raw)
        unit["loop"] = list(after[1])
        results.append([before[0],after[0],*(b-a for _,(a,b) in (before,after))])
    output.mkdir()
    for name in ("units","phrase-model.json","prosody.json","pronunciation.dict","stress.dict"):
        (output/name).symlink_to((source/name).resolve())
    (output/'bank.json').write_text(json.dumps(data,ensure_ascii=False,separators=(",",":")))
    print(audit_bank(output,read_voice(output),RESERVED))
    values = np.asarray(results)
    print(len(values),"loops",sum(values[:,1]<values[:,0]),"improved, median loss and frames",
          np.median(values,axis=0))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","source","output"):
        cli.add_argument(name,type=Path)
    args = cli.parse_args()
    build(args.corpus,args.source,args.output)
