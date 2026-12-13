#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare voiced MIDI joins with internal phone anchors in recorded units."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from experiments.archive.bank import RATE
from inference.frontend.text import SILENCE, VOWELS
from experiments.archive.intonation import PHASE_ONE, wheel_phase
from experiments.archive.build_bank import level_and_pitch
from experiments.evaluation.compare_book import ANALYSIS_RATE, FRAME, FREQUENCY_BANDS
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, read_voice


def transitions(score, units, all_phones=False, *, indexed=False):
    phases = {}

    def frame(event, anchor):
        at = event["at"]
        if not score.get("bend_range"):
            return at+anchor
        rate = event.get("storage_rate",RATE)
        if rate not in phases:
            phases[rate] = wheel_phase(score,rate)
        phase = phases[rate]
        return int(np.searchsorted(phase,phase[at]+anchor*PHASE_ONE*rate//RATE))

    def included(label):
        return label != SILENCE and (all_phones or label[0] in VOWELS)

    events = score["events"]
    for index,event in enumerate(events):
        unit = units[event["file"]]
        start = frame(event,unit["start"])
        if index:
            prior = events[index-1]
            left = units[prior["file"]]
            if "loop" in prior:
                from experiments.archive.vowel_loop import LEAD
                end = prior["at"]+prior["gate"]+LEAD
            else:
                end = frame(prior,left["stop"])
            label = unit["phones"][0]
            if (included(label) and label == left["phones"][-1]
                    and abs(start-end) <= .004*RATE
                    and end <= prior["at"]+prior["frames"]):
                item = (start+end)//2, label, "join", left["file"], unit["file"]
                yield (index,item) if indexed else item
        stop = min(frame(event,unit["stop"]),event["at"]+event["frames"])
        for label, offset in zip(unit["phones"][1:-1], unit.get("anchors", [])):
            anchor = frame(event,unit["start"]+offset)
            if included(label) and min(anchor-start,stop-anchor) >= .028*RATE:
                item = anchor, label, "internal", unit["file"], unit["file"]
                yield (index,item) if indexed else item


def filters():
    def mel(hz):
        return 2595*np.log10(1+hz/700)

    grid = mel(np.fft.rfftfreq(512, 1/ANALYSIS_RATE))
    edges = np.linspace(mel(170), mel(7300), FREQUENCY_BANDS+2)
    return np.array([np.maximum(0, np.minimum((grid-a)/(b-a), (c-grid)/(c-b)))
                     for a, b, c in zip(edges, edges[1:], edges[2:])])


def measure(path, audio, bank, units, all_phones=False):
    rate, pcm = wavfile.read(audio)
    if rate != RATE or pcm.ndim != 1 or pcm.dtype != np.int16:
        raise ValueError(f"Expected mono PCM16 at {RATE} Hz in {audio}")
    score = performance(path, bank, PRELUDE)
    signal = resample_poly(pcm.astype(float)/32768, ANALYSIS_RATE, RATE)
    weights = filters()
    window = np.hanning(FRAME+1)[:-1]
    offsets = np.arange(FRAME)-FRAME//2
    # The two 25 ms windows leave a 3 ms gap around the midpoint.
    distance = round(.014*ANALYSIS_RATE)
    positions = np.array([-distance, distance])[:, None] + offsets
    for frame, label, kind, left, right in transitions(score, units, all_phones):
        indices = positions + round(frame*ANALYSIS_RATE/RATE)
        if indices.min() < 0 or indices.max() >= len(signal):
            continue
        pair = signal[indices]
        spectrum = np.fft.rfft(pair*window, n=512)/window.sum()
        bands = 10*np.log10(np.maximum(1e-9, abs(spectrum)**2 @ weights.T))
        change = bands[1]-bands[0]
        level = 10*np.log10(1e-12 + np.mean(pair**2, axis=1))
        # Use the bank pitch detector on the actual mix. Keep the two
        # 30 ms analysis windows clear of the central crossfade.
        offset = round(.020*RATE)
        before, after = (level_and_pitch(pcm, frame+shift)[1] for shift in (-offset, offset))
        cents = round(float(1200*abs(np.log2(after/before))), 2) if before and after else None
        yield dict(clip=path.stem, seconds=round(frame/RATE, 5), phone=label, kind=kind,
                   left=left, right=right, pitch_step_cents=cents,
                   mel_step_db=round(float(np.std(change)), 3),
                   level_step_db=round(float(abs(level[1]-level[0])), 3))


def summarize(rows):
    """Report coverage separately so missing F0 never counts as a perfect join."""
    result = {}
    for kind in ("join", "internal"):
        group = [row for row in rows if row["kind"] == kind]
        if not group:
            continue
        pitched = [row["pitch_step_cents"] for row in group if row["pitch_step_cents"] is not None]
        result[kind] = {
            "count": len(group),
            "pitched": len(pitched),
            "pitch_coverage": round(len(pitched)/len(group), 4),
            "median_pitch_step_cents": round(float(np.median(pitched)), 2) if pitched else None,
            "p90_pitch_step_cents": round(float(np.percentile(pitched, 90)), 2) if pitched else None,
            "median_mel_step_db": round(float(np.median([row["mel_step_db"] for row in group])), 3),
            "median_level_step_db": round(float(np.median([row["level_step_db"] for row in group])), 3),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-phones", action="store_true", help="Include consonants in the report")
    parser.add_argument("--suffix", default="", help="Text appended to the MIDI stem for WAV lookup")
    parser.add_argument("bank", type=Path)
    parser.add_argument("clips", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("midi", nargs="+", type=Path)
    args = parser.parse_args()
    bank = read_voice(args.bank)
    if bank.get("intonation_zones"):
        parser.error("This diagnostic requires one MIDI key per sample")
    units = {u["file"]: u for u in bank["units"]}
    rows = [row for path in args.midi
            for row in measure(path, args.clips/f"{path.stem}{args.suffix}.wav", bank, units, args.all_phones)]
    if not rows:
        parser.error("No comparable phone transitions")
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    report = {"all": summarize(rows), "by_phone": {
        phone: summarize([row for row in rows if row["phone"] == phone])
        for phone in sorted({row["phone"] for row in rows})
    }}
    args.output.with_name(args.output.stem+"-summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n"
    )


if __name__ == "__main__":
    main()
