#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Match local spectral envelopes across common vowel joins in the PCM bank."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import firwin2,fftconvolve
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve

from experiments.archive.bank import RATE
from experiments.archive.build_bank import valid_cut
from experiments.archive.playback_colour import transform_bank
from experiments.archive.speech import pcm_file, read_voice

CENTRES = np.array([200,430,680,960,1300,1700,2150,2650,3200,3950,4900,6100])


def envelope(samples,rate,unit,side):
    sign = 1 if side=="start" else -1
    anchor = round(unit[side]*rate/RATE)
    if (unit["stop"]-unit["start"])<.025*RATE:
        return None
    half = round(.009*rate)
    mid = anchor+sign*round(.011*rate)
    frame = samples[mid-half:mid+half].astype(float)
    if len(frame)!=2*half or np.mean(frame**2)<350**2:
        return None
    frame -= frame.mean()
    power = abs(np.fft.rfft(np.hanning(len(frame))*frame,n=1024)/half)**2
    freq = np.fft.rfftfreq(1024,1/rate)
    sigma = np.maximum(140,.115*CENTRES)
    kernels = np.exp(-.5*((freq[:,None]-CENTRES)/sigma)**2)
    bands = power@kernels/kernels.sum(axis=0)
    return 10*np.log10(bands+max(1,bands.max()*1e-4))


def solve(profiles,pairs,penalty,*,fixed=()):
    """Minimize weighted disagreement with a diagonal prior on every endpoint."""
    if not np.isfinite(penalty) or penalty<=0:
        raise ValueError("Expected a positive correction penalty")
    ids = {key:i for i,key in enumerate(profiles)}
    links = [(ids[a,"stop"],ids[b,"start"],np.sqrt(n)) for a,b,n in pairs
             if (a,"stop") in ids and (b,"start") in ids and n>0]
    if not links:
        raise ValueError("No matched edges")
    i,j,w = zip(*links)
    n = len(profiles)
    graph = coo_matrix((w,(i,j)),shape=(n,n)).tocsr()
    graph += graph.T
    degree = np.asarray(graph.sum(axis=1)).ravel()
    laplacian = diags(degree)-graph
    values = np.stack(list(profiles.values()))
    # Preserve overall gain. Limit corrections to the shape of the spectrum.
    if values.ndim==2:
        values -= values.mean(axis=1,keepdims=True)
    prior = diags(penalty*(degree+2))
    free = np.array([key not in fixed for key in ids])
    system = (laplacian+prior).tocsr()[free][:,free]
    delta = np.zeros_like(values,dtype=float)
    if free.any():
        delta[free] = spsolve(system.tocsc(),-(laplacian@values)[free]).reshape(delta[free].shape)
    return dict(zip(ids,delta,strict=True))


def adjust(pcm,unit,corrections,depth):
    if unit.get("loop"):
        return pcm
    rate = unit.get("storage_rate",RATE)
    samples = pcm.astype(float)
    indices = np.arange(len(samples))
    delta = np.zeros_like(samples)
    for side in ("start","stop"):
        change = corrections.get((unit["file"],side))
        if change is None or not change.any():
            continue
        offset = abs(indices/rate-unit[side]/RATE)
        weight = np.cos(.5*np.pi*np.clip((offset-.011)/.025,0,1))**2
        frequency = np.r_[0,CENTRES,8400,rate/2]
        gain = np.r_[change[0],change,0.,0.]
        taps = firwin2(2*round(.004*rate)+1,frequency,10**(np.clip(gain*depth,-5,5)/20)-1,fs=rate)
        delta += weight*fftconvolve(samples,taps,mode="same")
    if not delta.any():
        return pcm
    first,last = np.flatnonzero(samples)[[0,-1]]
    safe = np.minimum(indices-first,last-indices)
    delta *= np.sin(.5*np.pi*np.clip((safe-6)/(.003*rate),0,1))**2
    # Reduce correction rather than changing the rest of a loud sample.
    active = abs(delta)>1e-8
    if active.any():
        headroom = (32767-np.sign(delta[active])*samples[active])/abs(delta[active])
        delta *= np.clip(headroom.min(),0,1)
    result = np.rint(samples+delta).astype("<i2")
    if not valid_cut(result):
        raise ValueError("Unusable waveform after filtering")
    return result


def build(source,output,pairs,depth,penalty):
    keys = {(a,"stop") for a,_,_ in pairs}|{(b,"start") for _,b,_ in pairs}
    profiles = {}
    for unit in read_voice(source)["units"]:
        pcm = np.asarray(pcm_file(source,unit["file"],raw=True))
        for side in ("start","stop"):
            key = unit["file"],side
            if key in keys:
                y = envelope(pcm,unit.get("storage_rate",RATE),unit,side)
                if y is not None:
                    profiles[key] = y
    corrections = solve(profiles,pairs,penalty)
    transform_bank(source,output,lambda pcm,unit:adjust(pcm,unit,corrections,depth))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","pairs","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--depth",type=float,default=1.)
    parser.add_argument("--penalty",type=float,default=.6)
    args = parser.parse_args()
    build(args.source,args.output,json.loads(args.pairs.read_bytes()),args.depth,args.penalty)
