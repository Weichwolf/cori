#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Reduce pitch disagreement between neighboring vowel edges before MIDI synthesis."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from experiments.archive.bank import RATE
from experiments.archive.build_bank import valid_cut
from experiments.archive.pitch_feedback import contour
from experiments.archive.playback_colour import transform_bank
from experiments.archive.speech import pcm_file, read_voice
from experiments.archive.splice_colour import solve


def adjust(pcm,unit,corrections,limit):
    if unit.get("loop"):
        return pcm
    rate = unit.get("storage_rate",RATE)
    first,last = np.flatnonzero(pcm)[[0,-1]]
    index = np.arange(len(pcm))
    offsets = np.zeros(len(index))
    for sign,side,edge in ((1,"start",first),(-1,"stop",last)):
        cents = corrections.get((unit["file"],side),0.)
        if abs(cents)<2:
            continue
        anchor = unit[side]*rate/RATE
        width = min(.046*rate,.48*(unit["stop"]-unit["start"])*rate/RATE)
        # Preserve the stored zero crossings. Keep near-constant speed over
        # the first few cycles, then recover the original clock smoothly.
        distance = (index-edge)*sign
        phase = np.clip((sign*(index-anchor)-.010*rate)/(width-.010*rate),0,1)
        slope = np.exp2(np.clip(cents,-limit,limit)/1200)-1
        offsets += sign*slope*np.maximum(0,distance)*(.5+.5*np.cos(np.pi*phase))
    if not offsets.any() or np.min(np.diff(index+offsets))<.65:
        return pcm
    values = map_coordinates(pcm.astype(float),[index+offsets],order=3)
    if np.max(abs(values))>32767:
        values *= 32767/np.max(abs(values))
    result = np.rint(values).astype("<i2")
    if not valid_cut(result):
        raise ValueError("Lost edge zero crossings")
    return result


def build(source,output,pairs,penalty,limit):
    keys = {(a,"stop") for a,_,_ in pairs}|{(b,"start") for _,b,_ in pairs}
    profiles = {}
    fixed = set()
    for unit in read_voice(source)["units"]:
        if unit["stop"]-unit["start"]<.040*RATE:
            continue
        edges = [(unit["file"],side) for side in ("start","stop") if (unit["file"],side) in keys]
        if not edges:
            continue
        pcm = np.asarray(pcm_file(source,unit["file"]))
        for key in edges:
            side = key[1]
            sign = 1 if side=="start" else -1
            times = unit[side]+sign*np.rint(RATE*np.array([.008,.011,.014])).astype(int)
            pitch,_ = contour(pcm,times)
            if np.all(np.isfinite(pitch)) and np.ptp(pitch)<100:
                profiles[key] = np.mean(pitch)
                if unit.get("loop"):
                    fixed.add(key)
    delta = solve(profiles,pairs,penalty,fixed=fixed)
    transform_bank(source,output,lambda pcm,unit:adjust(pcm,unit,delta,limit))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","pairs","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--limit",type=float,default=100.)
    parser.add_argument("--penalty",type=float,default=.6)
    args = parser.parse_args()
    build(args.source,args.output,json.loads(args.pairs.read_bytes()),args.penalty,args.limit)
