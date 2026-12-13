#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Gather complete inventory passages with sentence seams and aligned training gaps."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.paragraph_playback import records, WORK, VALID
from experiments.neural.pace_score import pauses
from training.corpus.control_data import check


def panel(training):
    for name, group, text, flags in records(WORK/"dash-joins", training=training, transitions=True):
        if (int(name.split("-")[0]) in VALID) == training:
            raise ValueError("Unexpected chapter partition")
        if any(row[5] in (".", "!", "?") for row in group[:-1]):
            yield name, group, text.replace("”?", "?”").replace("”!", "!”"), flags


def training_data(path):
    rows = json.loads(path.read_bytes())
    for name, _, _ in rows:
        track = int(name.split("-")[0])
        check(dict(id=name, track=track, role="inventory"))
        if track in VALID:
            raise ValueError("Development clip in training data")
    return rows


def collect():
    rows = []
    for name, group, text, _ in panel(True):
        # Training alignments only. No rendered timing information is required here.
        gaps = [r["actual"] for r in pauses(name, group)]
        rows.append((name, text, gaps))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.parse_args().output.write_text(json.dumps(collect()))
