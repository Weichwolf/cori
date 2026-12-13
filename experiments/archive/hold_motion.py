#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure 10 ms pitch steps around held notes after MIDI playback."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from experiments.archive.midi_speech import performance
from experiments.archive.pitch_feedback import contour
from experiments.archive.speech import PRELUDE, read_voice


def bridges(pitch):
    """Report jumps hidden by one indeterminate pitch frame separately."""
    missing = ~np.isfinite(pitch[1:-1])
    delta = abs(pitch[2:]-pitch[:-2])
    return delta[missing & np.isfinite(delta)]


def steps(signal, event):
    """Compare consecutive voiced frames through the release handoff."""
    gate = event["at"]+event["gate"]
    centres = np.arange(gate+441,event["at"]-442,-441)[::-1]
    pitch,_ = contour(signal,centres)
    delta = np.abs(np.diff(pitch))
    keep = np.isfinite(delta)
    across = bridges(pitch).tolist()
    if not keep.any():
        return len(delta),0,None,across
    worst = np.nanargmax(delta)
    return len(delta),int(keep.sum()),dict(cents=round(float(delta[worst]),2),
                 seconds=round(float(centres[worst]/RATE),5),file=event["file"]),across


def report(directory, run):
    bank = read_voice(directory)
    rows = []
    skipped = []
    total = valid = notes = 0
    for path in sorted(run.glob("*.mid")):
        score = performance(path,bank,PRELUDE)
        wav = run/"replay.wav" if path.name=='experiments.archive.speech.mid' else run/"clips"/(path.stem+"--python.wav")
        rate,signal = wavfile.read(wav)
        if rate!=RATE or signal.ndim!=1 or signal.dtype!=np.int16:
            raise ValueError("Expected mono 44.1 kHz PCM16")
        for event in score["events"]:
            if "loop" not in event:
                continue
            notes += 1
            n,k,peak,across = steps(signal,event)
            skipped.extend(across)
            total += n
            valid += k
            if peak:
                rows.append(dict(peak,case=path.stem))
    if not rows:
        raise ValueError("No voiced held notes")
    values = np.array([r["cents"] for r in rows])
    return dict(notes=notes,voiced_notes=len(rows),voiced_pairs=valid,pairs=total,
                median=round(float(np.median(values)),2),p90=round(float(np.percentile(values,90)),2),
                over_150=int(sum(values>150)),bridges=len(skipped),
                bridge_over_150=sum(x>150 for x in skipped),worst=sorted(rows,key=lambda r:-r["cents"])[:5])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank",type=Path)
    cli.add_argument("run",type=Path)
    args = cli.parse_args()
    print(json.dumps(report(args.bank,args.run),indent=2))
