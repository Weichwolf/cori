#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Model neighboring MIDI zones that play a shared, tuned sample."""

from array import array
from functools import cache, lru_cache
import math

from experiments.archive.bank import FIRST_KEY, RATE

PHASE_BITS = 15
PHASE_ONE = 1 << PHASE_BITS
PITCH_ONE = 1 << 16
PITCH_CORRECTION = 0xC29C
NEUTRAL_PITCH_OFFSET = 0x7FFFF
ROW_BITS = 8
HALF_PHASE_ROWS = 1 << (ROW_BITS-1)
TAPS = 8
SEMITONE_OFFSETS = (-1, 1)
HALF_RATE_OFFSET = 0x13ffdc


def header_pitch(key, rate, detune=64):
    if rate not in (RATE,RATE//2):
        raise ValueError("Unsupported storage rate")
    offset = HALF_RATE_OFFSET if rate==RATE//2 else NEUTRAL_PITCH_OFFSET
    if detune not in (64,96):
        raise ValueError("Unexpected oscillator bias")
    word = (key-FIRST_KEY)*PITCH_ONE+offset+(detune-64)*1024
    if not FIRST_KEY <= key <= 127 or not 0 < word < 1<<23:
        raise ValueError("Header pitch outside tuned sample range")
    return word


@lru_cache(maxsize=32768)
def increment(semitones, storage_rate=RATE):
    relative = round(semitones * PITCH_ONE) + PITCH_CORRECTION - header_pitch(FIRST_KEY,storage_rate)
    step, fraction = divmod(relative, PITCH_ONE)
    peak = (1 << 24) * 440 / RATE
    low, high = (round(peak * 2 ** ((index - 189) / 12))
                 for index in (168 + step, 169 + step))
    return low + ((high - low) * fraction >> 16)


def playback_zones(bank):
    samples = {unit["file"]: unit for unit in bank["units"]}
    yield from samples.values()
    for file, offset in bank.get("intonation_zones", ()):
        if offset not in SEMITONE_OFFSETS:
            raise ValueError(f"Unsupported speech sample pitch offset {offset}")
        unit = samples[file]
        rate = increment(offset)
        scale = PHASE_ONE / rate
        zone = {
            **unit, "key": unit["key"] + offset, "sample_increment": rate,
            "frames": round(unit["frames"] * scale),
            "start": round(unit["start"] * scale), "stop": round(unit["stop"] * scale),
            "pitch_start": unit["pitch_start"] / scale, "pitch_end": unit["pitch_end"] / scale,
        }
        if unit.get("anchors"):
            zone["anchors"] = [round(frame * scale) for frame in unit["anchors"]]
        if unit.get("pitch_anchors"):
            zone["pitch_anchors"] = [pitch / scale for pitch in unit["pitch_anchors"]]
        yield zone


@cache
def interpolation_rows():
    import numpy as np

    # The 128-half-phase bank recipe is documented in resampler_curve_laws.txt.
    taps = np.arange(TAPS) - 3
    phase = np.arange(HALF_PHASE_ROWS + 1) / (2 * HALF_PHASE_ROWS)
    offset = taps - phase[:, None]
    kernel = np.sinc(.707 * offset) * (.52 + .48 * np.cos(math.pi * offset / 4))
    return np.trunc(kernel * ((1 << 23) - 1) / (4 * kernel.sum(axis=1, keepdims=True))).astype(
        np.int64
    )


@cache
def phase_table():
    """Precompute the reversed taps for the upper half of the Q15 phase."""
    import numpy as np

    rows = interpolation_rows()
    return np.concatenate((rows[:-1],rows[:0:-1,::-1]))


def tuned_pcm(samples, rate):
    import numpy as np

    frames = round(len(samples) * PHASE_ONE / rate)
    phases = np.arange(frames, dtype=np.int64) * rate
    return array("h", interpolate(samples, phases).astype(np.int16).tolist())


def interpolate(samples, phases):
    """Read the sample at arbitrary Q15 positions with the folded phase table."""
    import numpy as np

    index = phases >> PHASE_BITS
    row = (phases >> (PHASE_BITS-ROW_BITS)) & ((1 << ROW_BITS)-1)
    rows = phase_table().take(row,axis=0)
    source = np.empty(len(samples)+TAPS-1,dtype=np.int64)
    source[:3] = source[-4:] = 0
    source[3:-4] = samples
    taps = np.lib.stride_tricks.sliding_window_view(source,TAPS)[index]
    total = np.einsum("ij,ij->i",rows,taps)
    result = np.rint(total / (1 << 21)).clip(-32768, 32767)
    return result.astype(np.int32)


def wheel_phase(score, storage_rate=RATE):
    """Integrate the shared wheel once, starting each voice at phase zero."""
    import numpy as np

    rates = np.empty(score["frames"], dtype=np.int64)
    first, rate = 0, increment(0,storage_rate)
    for frame, wheel in score["wheel"]:
        rates[first:frame] = rate
        rate = increment(wheel*score["bend_range"]/8192,storage_rate)
        first = frame
    rates[first:] = rate
    return rates.cumsum()-rates


def mix_bent(score, load):
    import numpy as np

    phase = wheel_phase(score)
    phases = {RATE:phase}
    mix = np.zeros(len(phase), dtype=np.int32)
    for note in score["events"]:
        samples = load(note["file"])
        at = note["at"]
        rate = note.get("storage_rate",RATE)
        if rate not in phases:
            phases[rate] = wheel_phase(score,rate)
        phase = phases[rate]
        positions = phase[at:at+note["frames"]] - phase[at]
        if "loop" in note:
            from experiments.archive.vowel_loop import extend, release
            length = int(positions[-1]//PHASE_ONE)+5
            data = extend(samples,note["loop"],length)
            voice = interpolate(data,positions)
            gate = note["gate"]
            voice[gate:] = np.rint(voice[gate:]*release())
            mix[at:at+len(voice)] += voice
            continue
        end = np.searchsorted(positions, len(samples)*PHASE_ONE)
        mix[at:at+end] += interpolate(samples, positions[:end])
    if score.get("balance"):
        from experiments.archive.speech_filter import parallel
        mix = parallel(mix,score["balance"],score["parallel_bp12"],score.get("filter_changes",()))
    if score.get("breath"):
        from experiments.archive.breath import apply_control
        return apply_control(mix,score["breath"])
    return mix
