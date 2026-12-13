#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Build a separate inventory using verified replacements for clips with lost separators."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK
from training.corpus.control_data import check, prepare
from training.corpus.control_clause import align
from training.corpus.splits import VALID


def restore_breaks(original, splits):
    """Preserve a lost dash as a clause break, consistent with CLI normalization."""
    result = original
    for i in reversed(splits):
        if i <= 0 or i >= len(original) or not original[i-1:i+1].isalpha():
            raise ValueError("Expected a split between letters")
        result = result[:i]+", "+result[i:]
    return result


def build(root, output, breaks):
    source = WORK/"four-books"
    records = json.loads((source/"clips.json").read_bytes())
    units = json.loads((WORK/"clause-units.json").read_bytes())
    changes = {}
    for split in ("validation", "training"):
        for row in json.loads((root/split/"clips.json").read_bytes()):
            check(row)
            name = row["id"]
            if (row["track"] in VALID) != (split == "validation") or name in changes:
                raise ValueError("Invalid replacement split")
            grid = root/split/"aligned/cori"/(name+".TextGrid")
            changes[name] = row, grid.resolve(strict=True)
    output.mkdir()
    corpus = output/"four-books"
    grids = corpus/"textgrids"
    grids.mkdir(parents=True)
    data = output/"control-all"
    data.mkdir()
    (corpus/"decoded").symlink_to((source/"decoded").resolve(strict=True))
    for link in ("source", "additional", "hard20"):
        (output/link).symlink_to((WORK/link).resolve(strict=True))
    kept = []
    for i, original in enumerate(records):
        check(original)
        name = original["id"]
        dest = data/(name+".npz")
        grid = grids/(name+".TextGrid")
        if name in changes:
            row, replacement = changes.pop(name)
            if row["text"].replace(" ", "") != original["text"].replace(" ", ""):
                raise ValueError("Changed inventory characters")
            grid.symlink_to(replacement)
            text = restore_breaks(original["text"], row["splits"]) if breaks else row["text"]
            row = dict(original, text=text, splits=row["splits"], split_width=2 if breaks else 1)
            if not prepare(row, corpus, data):
                raise ValueError(f"Cannot prepare {name}")
            new = list(align(row, corpus, dest))
            count = lambda spans: sum(len(s[4]) for s in spans)
            if count(new) >= count(units.get(name, [])) and new:
                records[i] = row
                kept.append((name, count(units.get(name, [])), count(new)))
                units[name] = new
                continue
            grid.unlink()
            dest.unlink()
        grid.symlink_to((source/"textgrids"/grid.name).resolve(strict=True))
        old = WORK/"control-all"/dest.name
        if old.exists():
            dest.symlink_to(old.resolve(strict=True))
    if changes:
        raise ValueError("Unknown inventory clips")
    (corpus/"clips.json").write_text(json.dumps(records))
    (output/"clause-units.json").write_text(json.dumps(units))
    (output/"replaced.json").write_text(json.dumps(kept, indent=2))
    for held in (False, True):
        selected = [(a, b) for name, a, b in kept if (int(name.split("-")[0]) in VALID) == held]
        print("validation" if held else "training", len(selected),
              "words", sum(a for a, b in selected), sum(b for a, b in selected))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--breaks", action="store_true")
    args = cli.parse_args()
    build(args.root, args.output, args.breaks)
