#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Delay vowel looping by retaining more of an aligned inventory recording."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.text import phone
from experiments.archive.book_cases import audit_bank
from experiments.archive.build_bank import level_and_pitch
from training.corpus.alignment_io import load_pcm, read_tier
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.finish_bank import sustain, write_fitted
from experiments.archive.intonation import PHASE_ONE, wheel_phase
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, pcm_file, read_voice


def limits(corpus, units):
    """Locate the exact training vowel used to cut each nucleus."""
    wanted = {(u["track"], u["phones"][0], (u["source_start"]+u["source_stop"])//2)
              for u in units if u.get("nucleus")}
    tracks = {key[0] for key in wanted}
    result = {}
    for clip in json.loads((corpus/"clips.json").read_bytes()):
        track = clip["track"]
        if track in EXCLUDED or clip["role"] != "inventory":
            raise ValueError("Expected isolated training data")
        if track not in tracks:
            continue
        offset = round(RATE*clip["offset_seconds"])
        for a, b, raw in read_tier(corpus/"textgrids"/(clip["id"]+".TextGrid"), "phones"):
            key = track, phone(raw), offset+round((a+b)*RATE/2)
            if key in wanted:
                result[key] = int((b-a)*RATE/2)
    if set(result) != wanted:
        raise ValueError("Source interval missing from aligned inventory")
    return result


def choose_take(original, signal, centre, margin):
    """Prefer a later first repeat while protecting pitch and level at both joins."""
    candidates = []
    for ms in range(110, 49, -10):
        half = round(ms*RATE/2000)
        if half+660 > margin:
            continue
        take = sustain(signal, original["phones"][0], original["track"], centre, half)
        if not take:
            continue
        unit, pcm = take
        measures = [level_and_pitch(signal, i) for i in range(centre-half, centre+half, 441)]
        if any(abs(pitch-unit["pitch_start"]) > 28 or level < -36 for level, pitch in measures):
            continue
        deviation = sum(abs(original[f"pitch_{side}"]-unit[f"pitch_{side}"])/10
                        + abs(original[f"level_{side}"]-unit[f"level_{side}"])/3
                        for side in ("start", "end"))
        extra = (unit["loop"][1]-unit["start"]-original["loop"][1]+original["start"])/RATE
        benefit = extra*1000-4*deviation
        if benefit > 0:
            for key in ("selector", "key", "velocity", "file"):
                unit[key] = original[key]
            candidates.append((benefit, unit, pcm))
    if candidates:
        _, unit, pcm = max(candidates, key=lambda t: t[0])
        return unit, pcm


def build(corpus, source, output):
    audit_bank(source, read_voice(source), EXCLUDED)
    bank = json.loads((source/'bank.json').read_bytes())
    edges = limits(corpus, bank["units"])
    cache, entries = {}, []
    durations = Counter()
    for unit in bank["units"]:
        new = None
        if unit.get("nucleus"):
            centre = (unit["source_start"]+unit["source_stop"])//2
            track = unit["track"]
            margin = edges[track, unit["phones"][0], centre]
            samples = load_pcm(corpus/"decoded", track, cache)
            new = choose_take(unit, samples, centre, margin)
            if new:
                durations[round(1000*(new[0]["stop"]-new[0]["start"])/RATE)] += 1
        entries.append(new or (unit, np.asarray(pcm_file(source, unit["file"], raw=True), dtype="<i2")))
    print("Extended nuclei by duration in ms", sorted(durations.items()))
    model = json.loads((source/"phrase-model.json").read_bytes())
    model["short_gate_ms"] = 40
    output.mkdir()
    (output/"units").mkdir()
    for name in ("prosody.json", "pronunciation.dict", "stress.dict"):
        shutil.copyfile(source/name, output/name)
    (output/"phrase-model.json").write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")))
    other = sum(p.stat().st_size for p in output.glob("*.json"))
    write_fitted(output, bank, entries, other)


def repeats(bank, paths):
    """Count actual frames after loop end, including the amplifier release."""
    total = held = repeated = notes = gates = after = 0
    for path in paths:
        score = performance(path, bank, PRELUDE)
        phase = wheel_phase(score)
        total += score["frames"]
        for note in score["events"]:
            if "loop" in note:
                at = note["at"]
                n = note["frames"]
                end = note["loop"][1]*PHASE_ONE
                initial = int(np.searchsorted(phase[at:at+n]-phase[at], end))
                repeated += n-initial
                gates += note["gate"]
                after += max(0, note["gate"]-initial)
                held += n
                notes += 1
    return dict(notes=notes, duration_s=round(total/RATE, 3), held_s=round(held/RATE, 3),
                repeated_s=round(repeated/RATE, 3), fraction=round(repeated/max(held, 1), 4),
                gate_s=round(gates/RATE, 3), repeated_before_off_s=round(after/RATE, 3),
                gate_fraction=round(after/max(gates, 1), 4))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", type=Path, nargs=2, metavar=("CORPUS", "OUTPUT"))
    mode.add_argument("--measure", type=Path, nargs="+")
    args = cli.parse_args()
    if args.build:
        build(args.build[0], args.source, args.build[1])
    else:
        print(repeats(read_voice(args.source), args.measure))
