#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Index local original/Python audio, measurements and source MIDI by passage."""

import argparse
import csv
import json
from pathlib import Path


def report(run):
    result = run/"result"
    rows = json.loads((result/"comparison.json").read_bytes())
    with (result/"words.csv").open() as stream:
        words = list(csv.DictReader(stream))
    if len(rows)<12 or not (result/"aggregate.json").is_file():
        raise ValueError("Expected a complete reserved comparison")
    lines = [
        "# Cori speech comparison", "",
        "Each WAV plays the recording, half a second of silence and the MIDI render.",
        "The three error columns show medians. Both gap counts use a 35 ms threshold.",
        "Flags are listening candidates. The last column shows the largest signed",
        "word duration discrepancy by magnitude. Negative values mean shorter playback.", "",
        "| Passage | MIDI | Words | dB | Cents | ms | Voiced coverage | New gaps | Extended | Flags | Word timing |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for key,row in sorted(rows.items()):
        case,variant = key.split("--")
        if variant!="python" or not (result/(key+"--ab.wav")).is_file() or not (run/(case+".mid")).is_file():
            raise ValueError(f"Missing Python comparison assets for {key}")
        aligned = [w for w in words if w["case"]==case and w["variant"]==variant]
        if not aligned or len(aligned)!=row["matched_words"]:
            raise ValueError(f"Incomplete word measurements for {key}")
        largest = max(aligned,key=lambda w:abs(float(w["duration_difference_ms"])))
        flags = sum(not p["repeats_at_voice_period"] for p in row["isolated_impulses"]["generated"])
        lines.append(
            f"| [{case}]({key}--ab.wav) | [SMF](../{case}.mid) | {len(aligned)} "
            f"| {row['median_mel_spectral_distance_db']} | {row['median_voiced_pitch_error_cents']} "
            f"| {row['median_absolute_word_duration_error_ms']} | {100*row['voiced_coverage']:.1f}% "
            f"| {row['new_gaps_over_35ms']} | {row['gaps_extended_by_over_35ms']} | {flags} "
            f"| {largest['word']} {float(largest['duration_difference_ms']):+.0f} ms |")
    lines.extend(["", "[Word data](words.csv) · [Summary](aggregate.json) · [Passage data](comparison.json)"])
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args = parser.parse_args()
    text = report(args.run)
    with (args.run/"result/listening.md").open("x") as stream:
        stream.write(text)
