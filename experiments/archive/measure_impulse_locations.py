#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Locate listening flags relative to MIDI triggers and aligned sample joins."""

import argparse
import json
from pathlib import Path

from experiments.archive.bank import RATE
from experiments.archive.measure_joins import transitions
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, read_voice


def distances(score, units, flags):
    joins = [frame for frame, _, kind, *_ in transitions(score, units, True) if kind == "join"]
    triggers = [event["at"] for event in score["events"]]
    for flag in flags:
        if flag["repeats_at_voice_period"]:
            continue
        location = flag["time_seconds"]*RATE
        yield tuple(min((abs(frame-location)*1000/RATE for frame in points), default=float("inf"))
                    for points in (joins, triggers))


def report(bank, run):
    units = {u["file"]:u for u in bank["units"]}
    rows = []
    cases = json.loads((run/"result/comparison.json").read_bytes())
    for name, case in cases.items():
        midi = run/"midi"/(name+".mid")
        if not midi.exists():
            midi = run/(name.split("--")[0]+".mid")
        score = performance(midi, bank, PRELUDE)
        rows.extend(distances(score, units, case["isolated_impulses"]["generated"]))
    counts = {ms:dict(join=sum(a < ms for a, b in rows), trigger=sum(b < ms for a, b in rows))
              for ms in (1, 3, 5, 10)}
    return dict(cases=len(cases), flags=len(rows), within_ms=counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(read_voice(args.bank), args.run), indent=2))
