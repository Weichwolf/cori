#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Pitch-synchronous overlap-add for stable voiced regions of inventory samples."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

from experiments.archive.bank import RATE
from experiments.archive.build_bank import valid_cut
from experiments.archive.pitch_feedback import contour
from experiments.archive.playback_colour import transform_bank


def shift_region(x, hz, rate, depth, target):
    """Blend two adjacent cycles at the desired phase, preserving the sample clock."""
    index = np.arange(len(x))
    phase = np.cumsum(hz/rate)
    delta = np.cumsum((target-hz)*(depth/rate))
    delta -= delta[len(x)//2]
    offset = delta % 1
    locations = np.interp(phase + [offset, offset-1], phase, index)
    a, b = map_coordinates(x, [locations], order=3)
    w = .5-.5*np.cos(np.pi*offset)
    result = a+w*(b-a)
    # Keep at least one full cycle untouched at uncertain voicing boundaries.
    margin = np.minimum(phase-phase[0], phase[-1]-phase)
    fade = .5-.5*np.cos(np.pi*np.clip((margin-1)/2,0,1))
    return x + fade*(result-x)


def normalize(pcm, unit, depth, target):
    if unit.get("loop") or unit.get("inhale"):
        return pcm
    rate = unit.get("storage_rate", RATE)
    scale = RATE//rate
    step = round(.004*rate)
    times = np.arange(2*step,len(pcm)-2*step,step)
    if len(times)<8:
        return pcm
    x = pcm.astype(float)
    cents, _ = contour(np.repeat(x,scale),times*scale)
    valid = np.isfinite(cents) & (abs(cents)<600)
    cuts = np.flatnonzero(~valid[1:] | ~valid[:-1] | (abs(np.diff(cents))>125))+1
    first,last = np.flatnonzero(pcm)[[0,-1]]
    for run in np.split(np.arange(len(times)),cuts):
        if len(run)<8:
            continue
        left = max(first,times[run[0]]-step)
        right = min(last,times[run[-1]]+step)
        hz = 214*np.exp2(gaussian_filter1d(cents[run],.8)/1200)
        freq = np.interp(np.arange(left,right),times[run],hz)
        x[left:right] = shift_region(x[left:right],freq,rate,depth,target)
    result = np.rint(x*min(1,32767/max(abs(x).max(),1))).astype("<i2")
    if not valid_cut(result):
        raise ValueError("Invalid resynthesis edge")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--depth",type=float,default=.65)
    parser.add_argument("--target",type=float,default=214)
    args = parser.parse_args()
    transform_bank(args.source,args.output,lambda x,u:normalize(x,u,args.depth,args.target))
