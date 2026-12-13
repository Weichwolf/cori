#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Check pitch-dependent sample selection in the experimental MIDI performance."""

import argparse
from collections import Counter
from pathlib import Path

from experiments.archive.bank import RATE
from experiments.archive.intonation import PITCH_ONE
from experiments.archive.midi_speech import read_tracks

# Default and experimental pitch ranges in semitones.
BEND_RANGE = 2
BEND_RANGES = (2,3,4)
WHEEL_CENTER = 8192
PITCH_BIAS = 8 * PITCH_ONE
GUARD_FRAMES = round(.005 * RATE)


def catalogue_key(key, wheel, detune=64, bend_range=BEND_RANGE):
    """Apply the initial DSP redirect count, assuming instantaneous bend."""
    if not 0 <= key < 128 or not -WHEEL_CENTER <= wheel < WHEEL_CENTER:
        raise ValueError("Invalid note or signed pitch wheel")
    if detune not in (64,96):
        raise ValueError("Expected neutral or half-semitone detune")
    pitch = key * PITCH_ONE - PITCH_BIAS + (detune-64)*1024
    pitch += wheel * bend_range * PITCH_ONE // WHEEL_CENTER
    # runtime_sample_selection.asm stores a one-based count in Y:D+24.
    count = (min(0x7fffff, max(0, pitch + PITCH_BIAS)) + PITCH_ONE) >> 16
    return count - 1


def limit_wheel(bends, hop, bend_range, cents_per_ms):
    """Bound wheel changes on the source clock without widening onset guards."""
    import numpy as np

    if not np.isfinite(cents_per_ms) or cents_per_ms<=0 or hop<=0 or bend_range<=0:
        raise ValueError("Expected positive finite wheel slew")
    step = int(cents_per_ms*hop*1000*WHEEL_CENTER/(RATE*100*bend_range))
    if step<1:
        raise ValueError("Wheel slew below one MIDI unit per step")
    step = min(step,2*WHEEL_CENTER)
    offset = np.arange(len(bends),dtype=np.int64)*step

    def lower(x):
        # Distance transform min_j(x[j] + step * abs(i-j)).
        left = np.minimum.accumulate(x-offset)+offset
        right = np.minimum.accumulate((x+offset)[::-1])[::-1]-offset
        return np.minimum(left,right)

    # The midpoint of the two Lipschitz envelopes smooths abrupt reversals.
    # Cap its magnitude by the original guarded curve at every point.
    x = np.asarray(bends,dtype=np.int64)
    ceiling = lower(abs(x))
    bends[:] = np.clip((lower(x)-lower(-x))//2,-ceiling,ceiling)


def guard_windows(size, hop, events, detune, bend_range):
    if hop<1 or detune not in (64,96) or bend_range not in BEND_RANGES:
        raise ValueError("Invalid sample selection settings")
    limit = round(.45*WHEEL_CENTER/bend_range) if detune==96 else 0
    for event in events:
        first = max(0,(event["at"]-GUARD_FRAMES)//hop)
        stop = min(size,(event["at"]+GUARD_FRAMES)//hop+1)
        if first<stop:
            yield first,stop,limit


def guard_limits(size, hop, events, detune, bend_range):
    """Hard catalogue bounds for optimizing an already guarded curve."""
    import numpy as np

    limits = np.empty((2,size),dtype=int)
    limits[0] = -WHEEL_CENTER
    limits[1] = WHEEL_CENTER-1
    for first,stop,limit in guard_windows(size,hop,events,detune,bend_range):
        limits[0,first:stop] = -limit
        limits[1,first:stop] = limit
    limits[:,-1] = 0
    return limits


def center_onsets(bends, hop, events, detune=64, bend_range=BEND_RANGE, glide_ms=0):
    """Keep attacks within the intended sample zone with a 5-cent margin when biased."""
    if hop < 1:
        raise ValueError("Expected a positive wheel step in frames")
    if glide_ms:
        import numpy as np
        from scipy.ndimage import gaussian_filter1d
        # Smooth only the displacement needed for key selection. Reapply the
        # bounds afterwards so neighbouring bends cannot change the sample.
        original = bends.copy()
    for first,stop,limit in guard_windows(len(bends),hop,events,detune,bend_range):
        bends[first:stop] = bends[first:stop].clip(-limit,limit)
        for edge in (first-1, stop):
            if 0 <= edge < len(bends):
                nearby = bends[first] if edge<first else bends[stop-1]
                bends[edge] = round((bends[edge]+nearby)*.5)


    if glide_ms:
        sigma = glide_ms*RATE/(1000*hop)
        shift = gaussian_filter1d((bends-original).astype(float),sigma,mode="nearest")
        bends[:] = np.rint(original+shift).clip(-WHEEL_CENTER,WHEEL_CENTER-1)
        center_onsets(bends,hop,events,detune,bend_range)


def onset_offsets(path, detune=64, bend_range=BEND_RANGE):
    _, events = read_tracks(path, allow_pitch_wheel=True)
    wheel = 0
    for tick, command, a, b in events:
        if command & 240 == 224:
            wheel = a + (b << 7) - WHEEL_CENTER
        elif command & 240 == 144 and b:
            yield tick, catalogue_key(a, wheel, detune, bend_range)-a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("midi", type=Path, nargs="+")
    parser.add_argument("--detune",type=int,choices=(64,96),default=64)
    parser.add_argument("--bend-range",type=int,choices=BEND_RANGES,default=BEND_RANGE)
    args = parser.parse_args()
    counts = Counter()
    for path in args.midi:
        offsets = list(onset_offsets(path,args.detune,args.bend_range))
        if not offsets:
            parser.error(f"No speech note onsets in {path}")
        counts.update(offset for _, offset in offsets)
    total = sum(counts.values())
    print(f"{counts[0]}/{total} expected keys, offset histogram {dict(sorted(counts.items()))}")
    if counts[0] != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
