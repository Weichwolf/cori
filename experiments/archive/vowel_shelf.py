#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Reduce excess fundamental energy without delaying the stored pitch marks."""

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from experiments.archive.bank import RATE
from experiments.archive.build_bank import valid_cut
from experiments.archive.playback_colour import transform_bank
from experiments.archive.phone_envelope import anchors_for, family


def voiced_weight(unit,indices,rate):
    """Use raised cosine ramps between voiced and unvoiced phone centres."""
    levels = np.asarray([{"V":.5,"N":1.}.get(family(label),0.) for label in unit["phones"]])
    anchors = np.asarray(anchors_for(unit))*rate/RATE
    position = np.interp(indices,anchors,np.arange(len(levels)))
    left = np.floor(position).astype(int)
    right = np.minimum(left+1,len(levels)-1)
    blend = .5-.5*np.cos(np.pi*(position-left))
    return levels[left]+blend*(levels[right]-levels[left])



def attenuate(pcm,unit,depth,corner,voiced=False):
    if not 0<=depth<=1 or not 0<corner<500:
        raise ValueError("Invalid shelf parameters")
    if unit.get("loop") or unit.get("inhale") or not depth or not pcm.any():
        return pcm
    rate = unit.get("storage_rate",RATE)
    sos = butter(3,corner,fs=rate,output="sos")
    bass = sosfiltfilt(sos,pcm.astype(float),padlen=min(24,len(pcm)-1))
    first,last = np.flatnonzero(pcm)[[0,-1]]
    indices = np.arange(len(pcm))
    margin = np.minimum(indices-first,last-indices)
    fade = np.sin(.5*np.pi*np.clip((margin-8)/(.004*rate),0,1))**2
    if voiced:
        fade *= voiced_weight(unit,indices,rate)
        if not fade.any():
            return pcm
    result = pcm-depth*fade*bass
    result = np.rint(result*min(1,32760/np.max(abs(result)))).astype("<i2")
    # Preserve near-silent units that would fall below the bank peak floor.
    if np.max(abs(result.astype(np.int32)))<75:
        return pcm
    if not valid_cut(result):
        raise ValueError("Shelf changed sample crossings")
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--depth",type=float,default=.48)
    cli.add_argument("--corner",type=float,default=235)
    cli.add_argument("--voiced",action="store_true")
    args = cli.parse_args()
    transform_bank(args.source,args.output,lambda pcm,u:attenuate(pcm,u,args.depth,args.corner,args.voiced))
