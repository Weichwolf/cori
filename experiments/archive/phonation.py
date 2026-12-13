#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Separate coherent voicing from local breath and turbulence at sample joins."""

import numpy as np

from experiments.archive.bank import RATE


def periodic_component(samples, positions, pitch_hz):
    period = RATE / pitch_hz
    earlier = positions - period
    later = positions + period
    if earlier[0] < 0 or later[-1] >= len(samples) - 1:
        return None
    first, stop = int(earlier[0]), int(later[-1]) + 2
    domain = np.arange(first, stop)
    window = samples[first:stop]
    left = np.interp(earlier, domain, window)
    middle = samples[positions].astype(float)
    right = np.interp(later, domain, window)

    autocorrelation = float(np.dot(left, right))
    energy = float(np.sqrt(np.dot(left, left) * np.dot(right, right)))
    if energy == 0 or autocorrelation / energy < .55:
        return None
    return (left + 2 * middle + right) / 4


def blend_sources(samples, first, last, rise, fall, onset_pitch, release_pitch):
    """Bake compatible overlap gains into the sample PCM for MIDI playback."""
    gain = rise * fall
    signal = samples[first:last + 1].astype(float)
    result = signal * gain
    for curve, pitch in ((rise, onset_pitch), (fall, release_pitch)):
        if pitch <= 0:
            continue
        indices = np.flatnonzero((curve > 0) & (curve < 1))
        if len(indices) < 5:
            continue
        coherent = periodic_component(samples, indices + first, pitch)
        if coherent is None:
            continue
        # Adjacent coherent pulses use equal gain. Uncorrelated residuals use
        # equal power, which keeps breath or frication present through the join.
        residual = signal[indices] - coherent
        result[indices] += residual * (np.sqrt(gain[indices]) - gain[indices])
    return result
