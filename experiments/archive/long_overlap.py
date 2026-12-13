#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Lengthen voiced crossfades within the unused tail of each sample allocation."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from experiments.archive.bank import HEADER_BYTES, PAGE_BYTES, RATE, sample_bytes, write_sample
from inference.frontend.text import VOWELS
from experiments.archive.book_cases import audit_bank
from experiments.archive.build_bank import crossfade, valid_cut
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import pcm_file, read_voice


def fit_period(x, anchor, rate, pitch):
    """Estimate the repeat interval on an inward-facing, substantially unfaded flank."""
    grid = anchor+np.arange(round(.003*rate),round(.011*rate))
    lags = np.arange(round(.86*rate/pitch),round(1.16*rate/pitch)+1)
    if grid[-1]+lags[-1]>=len(x):
        return None
    nearby = x[grid]
    repeated = x[grid+lags[:,None]]
    strength = np.sum(nearby*nearby)
    if strength < len(grid)*300**2:
        return None
    scores = 2*(repeated@nearby)/(strength+np.sum(repeated**2,axis=1))
    best = int(scores.argmax())
    if scores[best]<.82 or best in (0,len(lags)-1):
        return None
    return int(lags[best])


def repeat_cycle(x, begin, lag, times):
    """Fold two periods together with complementary Hann weights."""
    phase = np.arange(lag)
    first = .5-.5*np.cos(np.pi*phase/lag)
    cycle = first*x[begin+phase]+(1-first)*x[begin+phase+lag]
    return cycle[(times-begin)%lag]


def extend_edge(pcm, anchor, rate, pitch, extra):
    """Treat a release as a reversed attack, keeping the same crossing polarity."""
    if extra<.001*rate or not 130<=pitch<=340:
        return pcm
    x = pcm.astype(float)
    lag = fit_period(x,anchor,rate,pitch)
    if not lag:
        return pcm
    width = anchor+extra
    t = np.arange(-width,width+1)
    old = np.zeros(len(t))
    old[extra:] = x[:len(t)-extra]
    old_gain = crossfade(t,min(anchor,.005*rate))
    # Extrapolate from the first two fully audible periods.
    begin = round(.005*rate)
    if anchor+begin+2*lag>len(x):
        return pcm
    predicted = repeat_cycle(x[anchor:],begin,lag,t)
    trust = crossfade(t,.003*rate)
    raw = predicted*(1-trust)+trust*old/np.maximum(.08,old_gain)
    # Start at a rising zero crossing, leaving any preceding samples silent.
    crossings = np.flatnonzero((raw[:-1]<=0)&(raw[1:]>0))
    if not len(crossings) or crossings[0]>=extra:
        return pcm
    trim = int(crossings[0])
    while trim<extra:
        edge = np.rint(raw*crossfade(t,width-trim)).astype(np.int32)
        active = np.flatnonzero(edge)
        if len(active) and edge[active[0]]>0 and abs(edge).max()<=32767:
            return np.concatenate((edge[trim:].astype("<i2"),pcm[anchor+width+1:]))
        further = crossings[crossings>trim]
        if not len(further):
            break
        trim = int(further[0])
    return pcm


def expand(pcm, unit, milliseconds):
    if unit.get("loop") or unit.get("inhale") or unit["stop"]-unit["start"]<.045*RATE:
        return pcm
    rate = unit.get("storage_rate",RATE)
    spare = (unit["storage_bytes"]-PAGE_BYTES-HEADER_BYTES)//2-len(pcm)
    step = RATE//rate
    sides = []
    for i,anchor,pitch in [(0,round(unit["start"]/step),unit["pitch_start"]),
                           (-1,len(pcm)-1-round(unit["stop"]/step),unit["pitch_end"])]:
        if unit["phones"][i][0] in VOWELS and pitch and anchor>0:
            sides.append((i,anchor,pitch))
    for j,(i,anchor,pitch) in enumerate(sides):
        limit = min(spare//(len(sides)-j),round(milliseconds*.001*rate)-anchor)
        x = pcm if i==0 else pcm[::-1]
        updated = extend_edge(x,anchor,rate,pitch,limit)
        added = len(updated)-len(pcm)
        if not added:
            continue
        pcm = updated if i==0 else updated[::-1].copy()
        unit["frames"] += added*step
        if i==0:
            unit["start"] += added*step
            unit["stop"] += added*step
        spare -= added
    if not valid_cut(pcm) or sample_bytes(len(pcm))!=unit["storage_bytes"]:
        raise ValueError("Invalid cut or changed sample allocation")
    return pcm


def build(source, output, milliseconds):
    audit_bank(source,read_voice(source),RESERVED)
    bank = json.loads((source/'bank.json').read_bytes())
    output.mkdir()
    (output/"units").mkdir()
    for file in source.iterdir():
        if file.is_file() and file.name!='bank.json':
            shutil.copyfile(file,output/file.name)
    changes = []
    for unit in bank["units"]:
        pcm = np.asarray(pcm_file(source,unit["file"],raw=True))
        rate = unit.get("storage_rate",RATE)
        result = expand(pcm,unit,milliseconds)
        if len(result)==len(pcm):
            shutil.copyfile(source/unit["file"],output/unit["file"])
        else:
            changes.append(1000*(len(result)-len(pcm))/rate)
            write_sample(output/unit["file"],result.tobytes(),unit["key"],rate)
    (output/'bank.json').write_text(json.dumps(bank,ensure_ascii=False,separators=(",",":")))
    print(len(changes),"extended, median extra ms",np.median(changes) if changes else 0)
    print(audit_bank(output,read_voice(output),RESERVED))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--half-ms",type=float,default=10)
    args = parser.parse_args()
    if not 5<args.half_ms<=15:
        parser.error("Expected a half width above 5 and up to 15 ms")
    build(args.source,args.output,args.half_ms)
