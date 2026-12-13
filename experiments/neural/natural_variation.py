#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare the same word in distinct inventory readings of identical trigrams."""

import argparse
from collections import defaultdict
from functools import lru_cache
import json

import numpy as np
from scipy.io import wavfile

from training.corpus.corpus import NAMES, ROOT, book_path, partition_clips
from experiments.archive.bank import RATE
from inference.frontend.text import WORD
from training.corpus.alignment_io import read_tier
from experiments.evaluation.compare_book import rms, spectral_measure


def occurrences(base, book):
    rows = json.loads((base / "alignment/clips.json").read_bytes())
    groups = partition_clips(book, rows)
    allowed = set(groups["inventory"])
    folder = base / ("full-textgrids" if book == "frankenstein" else "textgrids")
    results = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["id"]):
        clip = row["id"]
        if clip not in allowed:
            continue
        grid = folder / "inventory/cori" / f"{clip}.TextGrid"
        if not grid.exists():
            continue
        marks = [(x, y, w) for x, y, w in read_tier(grid, "words") if w]
        unknown = [(x + y) / 2 for x, y, p in read_tier(grid, "phones") if p in {"spn", "unk", "<unk>"}]
        used = set()
        for left, mid, right in zip(marks, marks[1:], marks[2:]):
            triple = (left[2], mid[2], right[2])
            if triple in used or not all(WORD.fullmatch(w) for w in triple):
                continue
            if mid[1] - mid[0] < .025 or max(mid[0] - left[1], right[0] - mid[1]) > .035:
                continue
            if any(left[0] <= t < right[1] for t in unknown):
                continue
            used.add(triple)
            start, stop = (round((row["offset_seconds"] + t) * RATE) for t in mid[:2])
            results[triple].append((row["track"], start, stop))
    return results


def measure(base, book):
    @lru_cache(maxsize=4)
    def chapter(track):
        rate, pcm = wavfile.read(base / "alignment/decoded" / f"{track:02}.wav", mmap=True)
        if rate != RATE or pcm.dtype != np.int16 or pcm.ndim != 1:
            raise ValueError(f"Unexpected audio format for track {track}")
        return pcm

    def extract(entry):
        track, start, stop = entry
        data = chapter(track)[start:stop].astype(float) / 32768
        return spectral_measure(data)

    mel, pitch, duration = [], [], []
    voiced = 0
    for readings in occurrences(base, book).values():
        for first, second in zip(readings[::2], readings[1::2]):
            a, p = extract(first)
            b, q = extract(second)
            mel.append(rms(a - b))
            duration.append(abs((first[2] - first[1]) - (second[2] - second[1])) * 1000 / RATE)
            valid = np.isfinite(p) & np.isfinite(q)
            voiced += np.count_nonzero(np.isfinite(p))
            pitch.extend(abs(1200 * np.log2(q[valid] / p[valid])))
    if not mel or not pitch:
        raise ValueError(f"No comparable inventory readings for {book}")
    print(f"{book}: {len(mel)} word pairs, {len(pitch)}/{voiced} comparable voiced frames")
    for name, values in [("mel dB", mel), ("F0 cents", pitch), ("duration ms", duration)]:
        print(name, "p10 / p50 / p90", np.round(np.percentile(values, [10, 50, 90]), 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", choices=NAMES)
    book = parser.parse_args().book
    measure(book_path(ROOT / "local/cori-speech", book), book)
