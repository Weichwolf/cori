#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Prepare speech samples for the distribution of final pitch-wheel movements."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from experiments.archive.bank import RATE
from experiments.archive.bend_envelope import prepare
from experiments.archive.phone_envelope import family, anchors_for
from experiments.archive.playback_colour import transform_bank


def predict(bends,unit,mode):
    """Estimate a repeatable bend on the source clock, tapering at consonants."""
    from experiments.archive.expressive_midi import HOP

    count = len(bends)
    if mode=="mean":
        return bends.sum(axis=0)/(count+3)
    if mode not in ("vowel","down"):
        raise ValueError("Unknown formant preparation mode")
    # Suppress corrections that would shift oppositely bent notes farther
    # from their original spectra. Regularize rare positions toward zero.
    curves = gaussian_filter1d(bends.astype(float),2.,axis=1)
    median = np.median(curves,axis=0)
    agreement = np.mean(np.sign(curves),axis=0)
    expected = median*np.abs(agreement)*count/(count+2)
    weights = [float(family(p)=="V") for p in unit["phones"]]
    grid = np.arange(len(expected))*HOP
    expected *= np.interp(grid,anchors_for(unit),weights)
    if mode=="down":
        return np.minimum(expected,0)
    return expected


def build(source,profiles,output,mode,depth):
    if not 0<depth<=1:
        raise ValueError("Expected depth in (0,1]")

    def adjust(pcm,unit):
        if unit.get("inhale") or "loop" in unit or unit["file"] not in profiles:
            return pcm
        curve = predict(profiles[unit["file"]],unit,mode)
        return prepare(pcm,unit.get("storage_rate",RATE),curve,depth)

    transform_bank(source,output,adjust)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","profiles","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--mode",choices=("mean","vowel","down"),default="vowel")
    parser.add_argument("--depth",type=float,default=1.)
    args = parser.parse_args()
    with np.load(args.profiles,allow_pickle=False) as data:
        build(args.source,data,args.output,args.mode,args.depth)
