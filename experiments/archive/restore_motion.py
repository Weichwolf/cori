#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Restore short-term spectral contrast in stored one-shot speech regions."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import istft, stft

from experiments.archive.bank import RATE
from training.corpus.alignment_io import load_pcm
from experiments.archive.build_bank import valid_cut
from experiments.archive.phone_envelope import HOP, KNOTS, RESERVED, SIZE, WINDOW, mel
from experiments.archive.playback_colour import transform_bank
from experiments.archive.take_motion import positions, profiles


def restore(pcm,unit,original,depth,level_only=False):
    if unit["track"] in RESERVED:
        raise ValueError("Expected inventory recordings only")
    if unit.get("loop") or unit.get("inhale") or depth==0:
        return pcm
    rate = unit.get("storage_rate",RATE)
    factor = RATE//rate
    size,hop = SIZE//factor,HOP//factor
    if unit["stop"]-unit["start"]<.045*RATE or len(pcm)<size:
        return pcm
    window = WINDOW[::factor]
    freq,times,z = stft(pcm.astype(float)/32768,fs=rate,window=window,
                        nperseg=size,noverlap=size-hop)
    grid = times*RATE
    internal = np.minimum(grid-unit["start"],unit["stop"]-grid)
    weight = np.clip((internal-.004*RATE)/(.012*RATE),0,1)
    stored,level = profiles(pcm,np.rint(grid/factor).astype(int),rate)
    weight *= np.clip((level+55)/15,0,1)
    if level_only and original is None:
        raise ValueError("Level restoration requires the original take")
    if original is not None:
        raw,raw_level = profiles(original,positions(unit,grid),RATE)
        weight *= np.clip((raw_level+55)/15,0,1)
        difference = (raw_level-level)[:,None] if level_only else raw-stored
    else:
        difference = stored
    # Remove the slow spectral envelope, normalizing for missing context
    # near each edge so that fades do not drive the correction.
    sigma = .024*RATE/HOP
    average = gaussian_filter1d(difference*weight[:,None],sigma,axis=0)
    average /= np.maximum(.001,gaussian_filter1d(weight,sigma))[:,None]
    curve = gaussian_filter1d((difference-average)*weight[:,None],1.,axis=0)
    curve = np.clip(depth*curve,-6.,6.)
    if level_only:
        # Apply a continuous scalar envelope directly to the waveform.
        db = np.interp(np.arange(len(pcm))*factor,grid,curve[:,0])
        restored = pcm*10**(db/20)
    else:
        gain = np.array([np.interp(mel(freq),KNOTS[1:-1],row,left=0,right=0) for row in curve]).T
        eq = 10**(gain/20)
        power = abs(z)**2
        eq *= np.sqrt((power.sum(axis=0)+1e-10)/((power*eq**2).sum(axis=0)+1e-10))
        _,out = istft(z*eq,fs=rate,window=window,nperseg=size,noverlap=size-hop)
        restored = 32768*out[:len(pcm)]
    t = np.arange(len(pcm))*factor
    distance = np.minimum(t-unit["start"],unit["stop"]-t)
    fade = np.clip((distance-.003*RATE)/(.009*RATE),0,1)
    result = np.rint(pcm+(restored-pcm)*fade)
    if abs(result).max()>32767:
        return pcm
    result = result.astype("<i2")
    return result if valid_cut(result) else pcm


def build(corpus,source,output,depth,level_only=False):
    if not 0<depth<=2:
        raise ValueError("Expected depth in (0, 2]")
    cache = {}
    def transform(pcm,unit):
        if unit["track"] in RESERVED:
            raise ValueError("Reserved track in source bank")
        audio = load_pcm(corpus/"decoded",unit["track"],cache) if corpus else None
        return restore(pcm,unit,audio,depth,level_only)
    transform_bank(source,output,transform)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--corpus",type=Path)
    parser.add_argument("--depth",type=float,required=True)
    parser.add_argument("--level-only",action="store_true")
    args = parser.parse_args()
    build(args.corpus,args.source,args.output,args.depth,args.level_only)
