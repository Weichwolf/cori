#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Reuse unchanged clip spectra and compute newly eligible inventory mel targets."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK
from training.corpus.control_data import check
from training.corpus.reading_data import prepare


def build(work):
    clips = json.loads((work/"four-books/clips.json").read_bytes())
    for clip in clips:
        check(clip)
    units = json.loads((work/"clause-units.json").read_bytes())
    if set(units)-{c["id"] for c in clips}:
        raise ValueError("Unknown clips")
    old = WORK/"mel22"
    new = work/"mel22"
    missing = {k: v for k, v in units.items() if not (old/(k+".npy")).exists()}
    manifest = work/"missing-mels.json"
    manifest.write_text(json.dumps(missing))
    prepare(work/"four-books", manifest, new)
    for key in units:
        path = new/(key+".npy")
        if key not in missing:
            path.symlink_to((old/path.name).resolve(strict=True))
        mel = np.load(path, mmap_mode="r")
        if mel.ndim != 2 or mel.shape[1] != 80 or not len(mel):
            raise ValueError(f"Bad mel shape for {key}")
    print("verified", len(units), "computed", len(missing))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inventory", type=Path)
    args = cli.parse_args()
    build(args.inventory)
