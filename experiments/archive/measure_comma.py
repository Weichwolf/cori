#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Audit aligned comma gaps against MIDI timing, including inhalation notes."""

import argparse
import json
from pathlib import Path

import numpy as np

from inference.frontend.text import WORD
from training.corpus.alignment_io import read_tier
from experiments.archive.midi_speech import read_tracks
from experiments.archive.speech import PRELUDE


def speech_intervals(plan, midi):
    division, events = read_tracks(midi, allow_pitch_wheel=True)
    active = {}
    spans = []
    for tick, command, key, value in events:
        time = tick/(division*2) - PRELUDE
        if command & 240 == 144 and value:
            if key in active or key != plan["events"][len(spans)]["key"]:
                raise ValueError("Plan and MIDI attacks disagree")
            active[key] = len(spans)
            spans.append([time, None])
        elif command & 240 in (128, 144):
            spans[active.pop(key)][1] = time
    if active or len(spans) != len(plan["events"]):
        raise ValueError("Incomplete MIDI performance")
    return spans


def measure(folder):
    for path in sorted(folder.glob("*.plan.json")):
        case = path.name.split(".")[0]
        plan = json.loads(path.read_bytes())
        spans = speech_intervals(plan, folder/(case+".mid"))
        grids = []
        for version in ("original", "python"):
            grid = folder/"grids"/f"{case}--{version}.TextGrid"
            grids.append([(a,b,w) for a,b,w in read_tier(grid, "words") if WORD.fullmatch(w)])
        expected = [w for c in plan["clauses"] for w in c["words"]]
        if any([w for _,_,w in grid] != expected for grid in grids):
            raise ValueError(f"Unmatched words in {case}")
        count = 0
        for clause in plan["clauses"]:
            i = clause["first_event"]
            if count and clause["before"] == ",":
                # Include any inhalation within the break between spoken words.
                start = max(stop for (_,stop),event in zip(spans[:i],plan["events"][:i],strict=True)
                            if not event.get("inhale"))
                end = spans[i][0]
                gaps = [(grid[count-1][1], grid[count][0]) for grid in grids]
                ref, syn = (round((b-a)*1000) for a,b in gaps)
                overlap = max(0, min(end,gaps[1][1])-max(start,gaps[1][0]))
                yield dict(case=case, index=count, word=expected[count], original_ms=ref,
                           generated_ms=syn, midi_ms=round(1000*(end-start)),
                           review=end-start > .1 and overlap < (end-start)/2)
            count += len(clause["words"])


def report(folder):
    rows = list(measure(folder))
    if not rows:
        raise ValueError("No comma boundaries")
    errors = [abs(r["original_ms"]-r["generated_ms"]) for r in rows]
    return dict(count=len(rows), mean_ms=round(float(np.mean(errors)),2),
                median_ms=float(np.median(errors)), review=[r for r in rows if r["review"]], rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(report(parser.parse_args().folder), indent=2))
