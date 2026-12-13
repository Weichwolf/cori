#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Limit excess high-frequency burst contrast relative to the uncut inventory."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from experiments.archive.bank import RATE
from training.corpus.alignment_io import load_pcm
from experiments.archive.build_bank import valid_cut
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.playback_colour import transform_bank
from experiments.archive.trace_impulses import contrast, inventory_match


def candidates(x,rate):
    """Locate strong isolated changes independently of the rendered passages."""
    edge = abs(np.diff(x.astype(float),2))
    h,c = round(.0004*rate),round(.002*rate)
    energy = np.r_[0,np.cumsum(edge**2)]
    k = np.arange(c+h,len(edge)-c-h)
    power = np.maximum(energy[k-h]-energy[k-h-c],energy[k+h+c]-energy[k+h])
    ratio = edge[k]/np.maximum(15,np.sqrt(power/c))
    return k[find_peaks(ratio*(edge[k]>=140),height=7,distance=c)[0]]+1


def match_weight(x,high,k,rate,target):
    """Find the weakest local gain reduction reaching the requested contrast."""
    span = round(.0025*rate)
    region = slice(k-span,k+span+1)
    local = x[region]
    delta = high[region]*np.exp(-.5*(np.arange(-span,span+1)/(.00026*rate))**2)
    lo,hi = 0.,.75
    if contrast(local,span,rate)<=target:
        return lo
    for _ in range(7):
        mid = (lo+hi)/2
        if contrast(local-mid*delta,span,rate)>target:
            lo = mid
        else:
            hi = mid
    return hi


def prepare(pcm,unit,decoded,cache,match=False):
    if unit["track"] in RESERVED:
        raise ValueError("Expected inventory samples only")
    if unit.get("loop") or unit.get("inhale"):
        return pcm
    rate = unit.get("storage_rate",RATE)
    x = pcm.astype(float)
    mask = np.zeros(len(x))
    high = x-gaussian_filter1d(x,rate*.00004)
    for k in candidates(x,rate):
        original = load_pcm(decoded,unit["track"],cache)
        score,frame = inventory_match(pcm,unit,k,original)
        if score is None or score<.75:
            continue
        before = contrast(original,frame,RATE)
        after = contrast(x,k,rate)
        if before is None or after is None or after<=before+1.5:
            continue
        # Leave a 1.5 dB tolerance for changes of clock and recording level.
        excess = min(6.,after-before-1.5)
        weight = (match_weight(x,high,k,rate,after-excess) if match
                  else 1-10**(-excess/20))
        mask = np.maximum(mask,weight*np.exp(-.5*((np.arange(len(x))-k)/(.00026*rate))**2))
    if not mask.any():
        return pcm
    first,last = np.flatnonzero(pcm)[[0,-1]]
    indices = np.arange(len(x))
    mask *= np.clip((np.minimum(indices-first,last-indices)-8)/(.001*rate),0,1)
    result = np.rint(x-mask*high).astype("<i2")
    if not valid_cut(result):
        raise ValueError("Invalid sample endpoints")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","bank","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--match",action="store_true")
    args = parser.parse_args()
    cache = {}
    transform_bank(args.bank,args.output,lambda x,u:prepare(x,u,args.corpus/"decoded",cache,args.match))
