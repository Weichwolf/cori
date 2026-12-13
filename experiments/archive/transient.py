#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Soften isolated high-frequency bursts in the stored speech inventory."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from experiments.archive.bank import RATE
from experiments.archive.build_bank import valid_cut
from experiments.archive.playback_colour import transform_bank


def soften(pcm,unit,depth):
    if unit.get("loop") or unit.get("inhale") or not np.any(pcm):
        return pcm
    rate = unit.get("storage_rate",RATE)
    x = pcm.astype(float)
    # Keep the low-frequency excitation intact. Detect short bursts by
    # energy on both sides, so sustained frication does not trigger gain.
    high = x-gaussian_filter1d(x,rate*.000034)
    power = np.r_[0.,np.cumsum(high**2)]
    radius = round(rate*.0025)
    guard = round(rate*.00055)
    i = np.arange(radius+guard,len(x)-radius-guard)
    if not len(i):
        return pcm
    left = power[i-guard]-power[i-guard-radius]
    right = power[i+guard+radius]-power[i+guard]
    context = np.maximum(16,np.sqrt(np.maximum(left,right)/radius))
    strength = np.zeros(len(x))
    strength[i] = np.clip((abs(high[i])/context-7)/10,0,1)
    if not strength.any():
        return pcm
    mask = maximum_filter1d(strength,2*round(.00035*rate)+1)
    mask = gaussian_filter1d(mask,.00014*rate)
    first,last = np.flatnonzero(pcm)[[0,-1]]
    idx = np.arange(len(x))
    mask *= np.clip((np.minimum(idx-first,last-idx)-8)/(.001*rate),0,1)
    result = np.rint(x-depth*mask*high).clip(-32768,32767).astype("<i2")
    if not valid_cut(result):
        raise ValueError(f"Invalid endpoint in {unit['file']}")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--depth",type=float,default=.65)
    args = parser.parse_args()
    if not 0<args.depth<=1:
        parser.error("Expected depth in (0,1]")
    transform_bank(args.source,args.output,lambda pcm,u:soften(pcm,u,args.depth))
