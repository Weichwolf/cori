#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare pitch and level motion at joins and nearby in the same vowel."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, phone
from training.corpus.alignment_io import read_tier
from experiments.archive.measure_joins import transitions
from experiments.archive.midi_speech import performance
from experiments.archive.pitch_feedback import contour
from experiments.archive.speech import PRELUDE, read_voice


def motion(pcm, centre):
    positions = centre + np.rint(np.arange(-2, 3) * .005 * RATE).astype(int)
    pitch, level = contour(pcm, positions)
    if np.all(np.isfinite(pitch)):
        return (abs(np.diff(pitch)).max(), abs(np.diff(pitch, 2)).mean(),
                abs(np.diff(level)).max(), abs(np.diff(level, 2)).mean())
    return None


def measure(folder, directory, variant):
    bank = read_voice(directory)
    units = {u["file"]: u for u in bank["units"]}
    rows = []
    counts = dict(joins=0, reduced_rate_joins=0, eligible=0, voiced_pairs=0)
    paths = sorted((folder / "midi").glob(f"*--{variant}.mid"))
    if not paths:
        raise ValueError("No matching MIDI files")
    for path in paths:
        score = performance(path, bank, PRELUDE)
        rate, pcm = wavfile.read(folder / "clips" / (path.stem + ".wav"))
        if rate != RATE or pcm.ndim != 1 or pcm.dtype != np.int16:
            raise ValueError("Expected mono PCM16 at 44.1 kHz")
        grid = folder / "grids" / (path.stem + ".TextGrid")
        intervals = [(round(a*RATE), round(b*RATE)) for a, b, p in read_tier(grid, "phones")
                     if phone(p) and phone(p)[0] in VOWELS]
        joins = [(t, a, b) for t, _, kind, a, b in transitions(score, units) if kind == "join"]
        for t, left, right in joins:
            counts["joins"] += 1
            if any(units[u].get("storage_rate", RATE) != RATE for u in (left, right)):
                counts["reduced_rate_joins"] += 1
            # Keep the five 24 ms windows inside the same aligned vowel.
            margin = round(.022*RATE)
            for start, end in intervals:
                if not start + margin <= t <= end - margin:
                    continue
                offset = round(.025*RATE)
                other = t + offset if end - t >= t - start else t - offset
                if not start + margin <= other <= end - margin:
                    continue
                if any(abs(other - t2) < margin for t2, _, _ in joins):
                    continue
                counts["eligible"] += 1
                pair = motion(pcm, t), motion(pcm, other)
                if None not in pair:
                    rows.append(pair)
                break
    counts["voiced_pairs"] = len(rows)
    fields = ("max_step_cents", "curvature_cents", "max_step_db", "curvature_db")
    if rows:
        for name, data in zip(("join", "nearby"), np.asarray(rows).transpose(1, 0, 2)):
            counts[name] = dict(zip(fields, np.percentile(data, [50, 90], axis=0).T.round(3).tolist()))
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("variant")
    args = parser.parse_args()
    print(json.dumps(measure(args.folder, args.bank, args.variant), indent=2))
