#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Separate interpolation, re-trigger and relative timing errors on intact speech."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE, fade_half_width
from inference.frontend.text import phone
from experiments.archive.build_bank import crossfade, zero_crossings
from training.corpus.alignment_io import load_pcm, read_tier
from experiments.archive.intonation import PHASE_ONE, interpolate, wheel_phase
from experiments.archive.midi_speech import performance
from experiments.archive.phone_envelope import RESERVED, SIZE, WINDOW, spectrum
from experiments.archive.speech import PRELUDE, read_voice


def reference(pcm, phase):
    """Offline 64-tap Lanczos control at exactly the player's integrated phases."""
    source = np.pad(pcm, (31, 32))
    windows = np.lib.stride_tricks.sliding_window_view(source, 64)
    result = np.empty(len(phase))
    for i in range(0, len(phase), 4096):
        index, fraction = np.divmod(phase[i:i+4096], PHASE_ONE)
        delta = np.arange(-31, 33)-fraction[:, None]/PHASE_ONE
        kernel = np.sinc(delta)*np.sinc(delta/32)
        result[i:i+len(index)] = np.sum(windows[index]*kernel, axis=1)/kernel.sum(axis=1)
    return result


def pieces(pcm, labels):
    """Split at phone centres with complementary fades on identical source time."""
    left = 0
    previous_end = 0
    remaining = pcm.astype(np.int32)
    for a, b, label in labels:
        if not (symbol := phone(label)):
            continue
        mid = round((a+b)*RATE/2)
        width = fade_half_width(symbol)
        if mid-width <= previous_end or mid+width >= len(pcm):
            continue
        starts = zero_crossings(pcm, max(previous_end, mid-width-RATE//100), mid-width, mid-width, True)
        ends = zero_crossings(pcm, mid+width, mid+width+RATE//100, mid+width, False)
        if not starts or not ends:
            continue
        start, end = starts[0], ends[0]
        centre = (start+end)/2
        ramp = crossfade(np.arange(start, end)-centre, (end-start)/2)
        incoming = np.rint(pcm[start:end]*ramp).astype(np.int32)
        # Keep both positive half cycles at the cut even after PCM rounding.
        incoming[1] = max(1, incoming[1])
        incoming[-1] = min(pcm[end-1]-1, incoming[-1])
        part = remaining[left:end].copy()
        part[start-left:] -= incoming
        yield left, part.astype(np.int16)
        remaining[start:end] = incoming
        left, previous_end = start, end
    yield left, remaining[left:].astype(np.int16)


def replay(parts, phase, delay):
    """Delay alternate attacks to bound the effect of differential onset jitter."""
    result = np.zeros(len(phase))
    for i, (start, part) in enumerate(parts):
        target = start*PHASE_ONE
        at = np.searchsorted(phase, target)
        if at == len(phase):
            break
        if at and target-phase[at-1] < phase[at]-target:
            at -= 1
        at += (i % 2)*delay
        if at >= len(phase):
            break
        end = np.searchsorted(phase, phase[at]+len(part)*PHASE_ONE)
        result[at:end] += interpolate(part, phase[at:end]-phase[at])
    return result


def report(ref, test):
    def bands(x):
        frames = np.lib.stride_tricks.sliding_window_view(x, SIZE)[::256]
        return spectrum((np.fft.rfft(frames*WINDOW)/(32768*SIZE/2)).T).T
    a, b = bands(ref), bands(test)
    active = a.max(axis=1) > -55
    diff = (a-b)[active]
    distance = np.std(diff, axis=1)
    snr = 10*np.log10(np.sum(ref**2)/max(1e-12, np.sum((ref-test)**2)))
    return np.round([snr, *np.percentile(distance, [50, 95])], 3).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "bank", "midi", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--clip", default="01-0000")
    args = parser.parse_args()
    clips = json.loads((args.corpus/"clips.json").read_text())
    clip = next(c for c in clips if c["id"] == args.clip)
    if clip["role"] != "inventory" or clip["track"] in RESERVED:
        raise ValueError("Inventory recording required")
    start = round(clip["offset_seconds"]*RATE)
    source = load_pcm(args.corpus/"decoded", clip["track"], {})
    pcm = source[start:start+round(clip["duration"]*RATE)]
    labels = read_tier(args.corpus/"textgrids"/(args.clip+".TextGrid"), "phones")
    parts = list(pieces(pcm, labels))
    score = performance(args.midi, read_voice(args.bank), PRELUDE)
    args.output.mkdir(parents=True, exist_ok=True)
    print(len(parts), "pieces. SNR dB, median and p95 active-frame mel error dB")
    for name, wheel in (("flat", []), ("bent", score["wheel"])):
        phase = wheel_phase(dict(score, wheel=wheel))
        phase = phase[phase < len(pcm)*PHASE_ONE]
        baseline = reference(pcm, phase)
        full = interpolate(pcm, phase).astype(float)
        versions = {"reference": baseline, "full": full}
        print(name, "full vs reference", report(baseline, full))
        for ms in (0, .25, 1):
            test = replay(parts, phase, round(ms*RATE/1000))
            versions[f"delay-{ms}"] = test
            print(name, ms, "ms vs full", report(full, test))
        for kind, audio in versions.items():
            wavfile.write(args.output/f"{name}-{kind}.wav", RATE,
                          np.rint(audio).clip(-32768, 32767).astype(np.int16))


if __name__ == "__main__":
    main()
