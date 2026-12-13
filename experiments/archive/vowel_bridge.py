#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Use a recorded cycle as a common waveform at both ends of a vowel splice."""

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import resample
from scipy.ndimage import gaussian_filter1d

from experiments.archive.bank import RATE, fade_half_width
from experiments.archive.build_bank import crossfade, valid_cut
from experiments.archive.playback_colour import transform_bank
from experiments.archive.speech import pcm_file, read_voice


def templates(directory):
    """Select one repeated inventory waveform per vowel near the voice register."""
    best = {}
    for unit in read_voice(directory)["units"]:
        if not unit.get("nucleus") or not unit.get("loop"):
            continue
        a,b = unit["loop"]
        pitch = (unit["pitch_start"]+unit["pitch_end"])/2
        cycles = round((b-a)*pitch/RATE)
        if not cycles:
            continue
        actual = RATE*cycles/(b-a)
        error = abs(np.log2(actual/214))+abs(np.log2(actual/pitch))
        label = unit["phones"][0]
        if label in best and best[label][0]<=error:
            continue
        take = np.asarray(pcm_file(directory,unit["file"]),float)[a:b]
        pulse = resample(take,cycles*256).reshape(cycles,256).mean(axis=0)
        pulse -= pulse.mean()
        if pulse.std()>200:
            best[label] = error,pulse/pulse.std()
    return {label:w for label,(_,w) in best.items()}


def fit(pulse, phase, signal, active):
    """Fit a phase rotation of the common cycle to a clearly voiced flank."""
    t = phase[active]
    observed = signal[active].astype(float)
    observed -= observed.mean()
    if len(t)<32 or observed.std()<250:
        return None
    bins = np.rint(t).astype(int)%len(pulse)
    grouped = np.bincount(bins,weights=observed,minlength=len(pulse))
    score = np.fft.irfft(np.fft.rfft(pulse)*np.fft.rfft(grouped).conj(),n=len(pulse))
    shift = int(score.argmax())
    fitted = np.interp(phase+shift,np.arange(len(pulse)),pulse,period=len(pulse))
    corr = observed@fitted[active]/(np.linalg.norm(observed)*np.linalg.norm(fitted[active])+1e-8)
    if corr<.55:
        return None
    return fitted*observed.std()


def bridge(pcm, unit, waves, depth, low_only=False):
    if unit.get("loop") or unit.get("inhale") or unit["stop"]-unit["start"]<.048*RATE:
        return pcm
    rate = unit.get("storage_rate",RATE)
    original = pcm.astype(float)
    output = original.copy()
    first,last = np.flatnonzero(pcm)[[0,-1]]
    for i,sign,anchor,pitch in [(0,1,unit["start"],unit["pitch_start"]),
                                (-1,-1,unit["stop"],unit["pitch_end"])]:
        label = unit["phones"][i]
        if label not in waves or not 150<=pitch<=310:
            continue
        t = (np.arange(len(pcm))*RATE/rate-anchor)/RATE
        distance = sign*t
        active = (distance>=.004)&(distance<=.016)
        pulse = waves[label]
        fitted = fit(pulse,t*pitch*len(pulse),pcm,active)
        if fitted is None:
            continue
        width = min(fade_half_width(label),sign*(anchor-(first if sign>0 else last)*RATE/rate))
        if width<.002*RATE:
            continue
        gain = crossfade(distance*RATE,width)
        taper = .5+.5*np.cos(np.pi*np.clip((distance-.003)/.017,0,1))
        margin = np.minimum(np.arange(len(pcm))-first,last-np.arange(len(pcm)))
        taper *= np.sin(.5*np.pi*np.clip((margin-5)/(.001*rate),0,1))**2
        delta = fitted*gain-original
        if low_only:
            # Preserve the upper formants and turbulence of the original edge.
            delta = gaussian_filter1d(delta, rate/(2*np.pi*850))
        output += depth*taper*delta
    if abs(output).max()>32767:
        return pcm
    result = np.rint(output).astype("<i2")
    if not valid_cut(result):
        raise ValueError("Vowel bridge changed cut endpoints")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--depth",type=float,default=.6)
    parser.add_argument("--low-only",action="store_true")
    args = parser.parse_args()
    if not 0<args.depth<=1:
        parser.error("Expected a bridge depth in (0,1]")
    waves = templates(args.bank)
    transform_bank(args.bank,args.output,lambda pcm,u:bridge(pcm,u,waves,args.depth,args.low_only))
