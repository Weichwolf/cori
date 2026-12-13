#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Match low-frequency power of vowel edges across the stored inventory."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS
from experiments.archive.build_bank import valid_cut
from experiments.archive.playback_colour import transform_bank
from experiments.archive.speech import pcm_file, read_voice


def edges(pcm, unit):
    """Sample the two sides just inside the fade, on the unbent clock."""
    rate = unit.get("storage_rate", RATE)
    if unit.get("inhale") or unit["stop"]-unit["start"] < .032*RATE:
        return
    for i, sign, name in [(0, 1, "start"), (-1, -1, "stop")]:
        label = unit["phones"][i]
        if label[0] not in VOWELS or not unit["pitch_"+("start" if i == 0 else "end")]:
            continue
        anchor = unit[name]*rate/RATE
        centre = round(anchor + sign*.011*rate)
        half = round(.006*rate)
        frame = pcm[centre-half:centre+half].astype(float)
        if len(frame) != 2*half:
            continue
        spec = np.fft.rfft(frame*np.hanning(len(frame)))/half
        freq = np.fft.rfftfreq(len(frame), 1/rate)
        power = abs(spec)**2
        bands = np.array([power[(freq >= a) & (freq < b)].sum()
                          for a,b in [(80,450),(450,1100),(1100,4500)]])
        if bands.sum() > 500**2:
            yield label, anchor, 10*np.log10(1+bands)


def targets(directory):
    rows = defaultdict(list)
    for unit in read_voice(directory)["units"]:
        pcm = np.asarray(pcm_file(directory, unit["file"], raw=True))
        for label, _, profile in edges(pcm, unit):
            rows[label].append(profile)
    return {k: np.median(v, axis=0) for k,v in rows.items() if len(v)>=6}


def match(pcm, unit, profiles, depth, tilt=0.):
    if unit.get("loop") or not depth:
        return pcm
    rate = unit.get("storage_rate", RATE)
    indices = np.arange(len(pcm))
    corrections = np.zeros((2, len(pcm)))
    splice = np.zeros(len(pcm))
    for label, anchor, profile in edges(pcm, unit):
        if label not in profiles:
            continue
        # Preserve the upper formants. Bring the bass and lower midrange
        # toward the same phone in the inventory over the first or last 35 ms.
        distance = abs(indices-anchor)/rate
        weight = .5+.5*np.cos(np.pi*np.clip((distance-.009)/.026,0,1))
        # At midpoint coherent bass adds, while upper partials often cancel.
        splice += tilt*np.exp(-.5*(distance/.004)**2)
        corrections += depth*np.clip(profiles[label][:2]-profile[:2],-6,6)[:,None]*weight
    if not (corrections.any() or splice.any()):
        return pcm
    src = pcm.astype(float)
    # Symmetric low-pass differences introduce no extra delay.
    bass, lower = (gaussian_filter1d(src, rate/(2*np.pi*f)) for f in (430,1000))
    gains = 10**(corrections/20)-1
    delta = gains[0]*bass+gains[1]*(lower-bass)
    if tilt:
        treble = src-gaussian_filter1d(src, rate/(2*np.pi*1900))
        delta += (10**(-splice/20)-1)*bass+(10**(splice/20)-1)*treble
    first,last = np.flatnonzero(src)[[0,-1]]
    margin = np.minimum(indices-first, last-indices)
    output = src+delta*np.sin(.5*np.pi*np.clip((margin-5)/(.003*rate),0,1))**2
    output *= min(1.,32760/np.max(abs(output)))
    result = np.rint(output).astype("<i2")
    if not valid_cut(result):
        raise ValueError("Edge correction changed sample crossings")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--depth", type=float, default=.75)
    parser.add_argument("--tilt", type=float, default=0.)
    args = parser.parse_args()
    if not 0 <= args.tilt <= 3:
        parser.error("Expected 0 to 3 dB of edge tilt")
    if not 0 < args.depth <= 1:
        parser.error("Expected a correction depth in (0,1]")
    profiles = targets(args.bank)
    transform_bank(args.bank, args.output, lambda pcm,u: match(pcm,u,profiles,args.depth,args.tilt))
