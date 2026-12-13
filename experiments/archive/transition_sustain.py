#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Add high-correlation sustain loops to the voiced ends of speech transitions."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS
from experiments.archive.book_cases import audit_bank
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import pcm_file, read_voice
from experiments.archive.vowel_loop import choose


def similarity(x, pair):
    """Measure waveform continuity and penalize mismatched power at restart."""
    half = round(.003*RATE)
    left, right = (x[t-half:t+half] for t in pair)
    return float(2*(left@right)/max(1., left@left+right@right))


def candidates(directory, units):
    for unit in units:
        if (unit.get("storage_rate", RATE) != RATE or "loop" in unit
                or unit.get("nucleus") or not unit["pitch_end"]
                or unit["phones"][-1][0] not in VOWELS):
            continue
        data = np.asarray(pcm_file(directory, unit["file"]), dtype=float)
        pair = choose(data, unit)
        if pair:
            yield similarity(data, pair), unit, pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--minimum", type=float, default=.98)
    parser.add_argument("--limit", type=int, default=180)
    args = parser.parse_args()
    if not .85 <= args.minimum <= 1 or args.limit < 1:
        parser.error("Expected a positive limit and a minimum in [0.85, 1]")
    audit_bank(args.source, read_voice(args.source), RESERVED)
    bank = json.loads((args.source/'bank.json').read_bytes())
    model = json.loads((args.source/"phrase-model.json").read_bytes())
    model["sustain_transitions"] = True
    ranked = sorted(candidates(args.source, bank["units"]), key=lambda row: -row[0])
    selected = [row for row in ranked if row[0] >= args.minimum][:args.limit]
    for _, unit, pair in selected:
        unit["loop"] = pair
    print(len(selected), "new loops", flush=True)
    args.output.mkdir()
    for item in args.source.iterdir():
        if item.name not in ('bank.json', "phrase-model.json"):
            (args.output/item.name).symlink_to(item.resolve())
    for name, data in [('bank.json', bank), ("phrase-model.json", model)]:
        (args.output/name).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print(audit_bank(args.output, read_voice(args.output), RESERVED), flush=True)


if __name__ == "__main__":
    main()
