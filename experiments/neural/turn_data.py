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


def secret_agent_data(root):
    """Collect aligned sentence gaps from the ten approved inventory chapters."""
    return aligned_inventory(root, "secret-agent")


def aligned_inventory(root, edition):
    """Read sentence gaps on the alignment clock from approved inventory chapters."""
    from inference.frontend.clauses import clauses
    from inference.frontend.text import WORD
    from training.corpus.alignment_io import read_tier
    from training.corpus.prepare_willows import EDITIONS

    _, _, offset, reserved, _ = EDITIONS[edition]
    result = []
    for clip in json.loads((root/"clips.json").read_bytes()):
        check(clip)
        if not offset < clip["track"] < min(reserved):
            raise ValueError(f"Expected {edition} inventory chapters")
        path = root/"textgrids"/(clip["id"]+".TextGrid")
        if not path.is_file():
            continue
        aligned = [(a, b, w) for a, b, w in read_tier(path, "words") if WORD.fullmatch(w)]
        text = clip["text"].replace('"?', '?"').replace('"!', '!"')
        parts = list(clauses(text, complete=True))
        if [word for group, _ in parts for word in group] != [w for _, _, w in aligned]:
            continue
        if not any(mark in (".", "?", "!") for _, mark in parts[:-1]):
            continue
        gaps = []
        index = 0
        for words, _ in parts[:-1]:
            index += len(words)
            gaps.append(max(0, round(1000*(aligned[index][0]-aligned[index-1][1]))))
        result.append((clip["id"], text, gaps))
    return result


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
