#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Recover local inventory timing from short waveform matches in prepared samples."""

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from experiments.archive.bank import RATE
from training.corpus.alignment_io import load_pcm
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import pcm_file, read_voice


def track_delay(source, target, rate):
    """Find a continuous local offset around the nominal source clock."""
    half = round(.006*rate)
    hop = round(.004*rate)
    grid = np.arange(half, len(target)-half, hop)
    if len(grid)<3:
        return None
    radius = round(.007*rate)
    # The caller supplies signals at 11.025 kHz to bound the state space.
    kernel = np.hanning(2*half)
    padded = np.pad(source, radius)
    a = padded[grid[:,None]+np.arange(-half,half+2*radius)]
    b = target[grid[:,None]+np.arange(-half,half)]
    n = 1 << (a.shape[1]-1).bit_length()
    f = np.fft.rfft(a, n)
    def dot(x, pattern):
        return np.fft.irfft(x*np.fft.rfft(pattern, n).conj(),n)[:,:2*radius+1]
    numerator = dot(f, b*kernel)
    power = dot(np.fft.rfft(a*a,n), kernel)
    reference = np.sum(b*b*kernel, axis=1)
    similarity = numerator/np.sqrt(np.maximum(1., power)*np.maximum(1.,reference[:,None]))
    score = np.where(reference[:,None] > kernel.sum()*100**2, similarity, 0.)
    offsets = np.arange(-radius,radius+1)
    score -= .05*(offsets/radius)**2
    steps = np.arange(-4,5)
    choices = np.clip(offsets[:,None]+radius+steps, 0, 2*radius)
    back = []
    for i in range(1,len(grid)):
        previous = score[i-1,choices]-.012*steps**2
        winner = np.argmax(previous,axis=1)
        score[i] += previous[np.arange(len(offsets)), winner]
        back.append(choices[np.arange(len(offsets)), winner])
    path = [int(score[-1].argmax())]
    for row in reversed(back):
        path.append(row[path[-1]])
    index = np.array(path[::-1])
    i = np.arange(len(grid))
    x,y,z = (similarity[i, np.clip(index+k,0,2*radius)] for k in (-1,0,1))
    fraction = np.clip(.5*(z-x)/np.maximum(1e-8,2*y-x-z),-.5,.5)
    return grid, offsets[index]+fraction, similarity[:,radius], y


def aligned(pcm, unit, decoded, cache):
    if unit["track"] in RESERVED:
        raise ValueError("Expected inventory samples only")
    if unit.get("loop") or unit.get("inhale"):
        return None
    audio = load_pcm(decoded, unit["track"], cache)
    rate = unit.get("storage_rate", RATE)
    ratio = (unit["source_stop"]-unit["source_start"])/(unit["stop"]-unit["start"])
    start = unit["source_start"]-ratio*unit["start"]
    positions = start+np.arange(len(pcm))*(RATE/rate)*ratio
    lo = max(0,int(positions[0])-40)
    hi = min(len(audio),int(positions[-1])+41)
    src = audio[lo:hi].astype(float)
    if rate < RATE:
        src = resample_poly(src, 1, RATE//rate)
    grid = np.arange(len(src))
    clock = (positions-lo)*rate/RATE
    step = rate//11025
    raw = resample_poly(np.interp(clock,grid,src),1,step)
    stored = resample_poly(pcm.astype(float),1,step)
    path = track_delay(raw, stored, rate//step)
    if path is None:
        return None
    t,delay,before,after = path
    correction = np.interp(np.arange(len(pcm)), t*step, delay*step)
    return np.interp(clock+ratio*correction,grid,src), t*step, before, after, delay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    cache, rows = {}, []
    for unit in read_voice(args.bank)["units"]:
        pcm = np.asarray(pcm_file(args.bank,unit["file"],raw=True))
        data = aligned(pcm,unit,args.corpus/"decoded",cache)
        if data is None:
            continue
        _,t,before,after,delay = data
        x = t*RATE/unit.get("storage_rate",RATE)
        inside = (x>unit["start"]+.010*RATE)&(x<unit["stop"]-.010*RATE)
        rows.append(np.column_stack((before,after,abs(delay)/11.025))[inside])
    result = np.concatenate(rows)
    print(len(result), "windows. Correlation before and after, absolute lag in ms")
    print(np.percentile(result,[10,50,90],axis=0).round(3))
    print("Above 0.8:", (result[:,:2]>.8).sum(axis=0))


if __name__ == "__main__":
    main()
