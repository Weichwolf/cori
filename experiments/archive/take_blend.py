#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Blend aligned inventory detail into the interior of one-shot speech samples."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from experiments.archive.bank import RATE
from experiments.archive.build_bank import valid_cut
from experiments.archive.playback_colour import transform_bank
from experiments.archive.take_alignment import aligned


def blend(pcm, unit, data, depth, upper=False):
    if data is None or not depth:
        return pcm
    raw,t,_,confidence,_ = data
    rate = unit.get("storage_rate", RATE)
    samples = np.arange(len(pcm))
    frames = samples*RATE/rate
    distance = np.minimum(frames-unit["start"], unit["stop"]-frames)
    edge = np.sin(.5*np.pi*np.clip((distance-.006*RATE)/(.014*RATE),0,1))**2
    trust = np.clip((confidence-.70)/.23,0,1)
    trust = np.interp(samples,t,gaussian_filter1d(trust,1.2))
    weight = depth*trust*edge
    if weight.max()<.05:
        return pcm
    x = pcm.astype(float)
    span = round(.035*rate)

    def power(y):
        return np.maximum(0, uniform_filter1d(y*y,span))+100**2

    gain = np.sqrt(power(x)/power(raw)).clip(.25,4)
    correction = raw*gain-x
    if upper:
        correction -= gaussian_filter1d(correction, rate/(2*np.pi*1650))
    delta = correction*weight
    # Keep the gain of the stored edges even if the mixed interior peaks.
    limit = (32767-abs(x))/np.maximum(1.,abs(delta))
    result = np.rint(x+delta*max(0.,min(1.,limit.min()))).astype("<i2")
    if not valid_cut(result):
        raise ValueError("Invalid aligned sample endpoints")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","bank","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--depth",type=float,default=.5)
    parser.add_argument("--upper",action="store_true")
    args = parser.parse_args()
    if not 0<args.depth<=1:
        parser.error("Expected depth in (0,1]")
    cache = {}

    def prepare(pcm,unit):
        data = aligned(pcm,unit,args.corpus/"decoded",cache)
        return blend(pcm,unit,data,args.depth,args.upper)

    transform_bank(args.bank,args.output,prepare)


if __name__ == "__main__":
    main()
