#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Shape modulation rates independently above and below the first formant region."""

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from experiments.archive.bank import RATE
from experiments.archive.build_bank import valid_cut
from experiments.archive.playback_colour import transform_bank


def envelope(signal,rate,limits,amount):
    """Compute a bounded correction from modulation in the specified Hz band."""
    hop = round(.001*rate)
    grid = np.arange(0,len(signal),hop)
    power = np.add.reduceat(signal*signal,grid)/np.diff(np.r_[grid,len(signal)])
    floor = max(100**2,power.max()*.0001)
    db = 10*np.log10(floor+power)
    sos = butter(2,limits,btype="bandpass",fs=rate/hop,output="sos")
    motion = sosfiltfilt(sos,db)
    # Soft saturation keeps isolated stop releases from dominating.
    correction = 3*np.tanh(amount*motion/3)
    gain = 10**(np.interp(np.arange(len(signal)),grid,correction)/20)
    before = np.dot(signal,signal)
    after = np.dot(signal*gain,signal*gain)
    return gain*np.sqrt((1+before)/(1+after))


def prepare(pcm,unit,upper,lower):
    if unit.get("loop") or unit.get("inhale") or not (upper or lower):
        return pcm
    rate = unit.get("storage_rate",RATE)
    if len(pcm)<.060*rate or not pcm.any():
        return pcm
    signal = pcm.astype(float)
    low = sosfiltfilt(butter(3,900,fs=rate,output="sos"),signal)
    high = signal-low
    delta = np.zeros_like(signal)
    if upper:
        delta += high*(envelope(high,rate,(12,52),upper)-1)
    if lower:
        delta += low*(envelope(low,rate,(60,145),-lower)-1)
    first,last = np.flatnonzero(pcm)[[0,-1]]
    position = np.arange(len(pcm))
    margin = np.minimum(position-first,last-position)
    delta *= np.sin(.5*np.pi*np.clip((margin-8)/(.012*rate),0,1))**2
    peak = np.max(abs(signal+delta))
    if peak>32767:
        return pcm
    result = np.rint(signal+delta).astype("<i2")
    return result if valid_cut(result) else pcm


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--upper",type=float,default=0.)
    cli.add_argument("--lower",type=float,default=0.)
    args = cli.parse_args()
    if not 0<=args.upper<=1 or not 0<=args.lower<=1 or not (args.upper or args.lower):
        cli.error("Expected at least one positive depth, with both in [0, 1]")
    transform_bank(args.source,args.output,lambda x,u:prepare(x,u,args.upper,args.lower))
