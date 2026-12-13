# SPDX-License-Identifier: GPL-3.0-only
"""Build inventory-only phone clocks, pitch supervision and waveform targets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from inference.frontend.text import SILENCE, phone
from training.corpus.alignment_io import RATE, load_pcm, read_tier
from training.corpus.corpus_split import EXCLUDED

SR = 16000
HOP = 160
_CACHE = {}


def check(row):
    track = row["track"]
    if (track in EXCLUDED or row["role"] != "inventory" or
            not row["id"].startswith(f"{track:02}-") or not row["id"].split("-", 1)[1].isdigit()):
        raise ValueError("Expected inventory audio only")


def prepare(row, root, out):
    import parselmouth
    check(row)
    grid = root/"textgrids"/(row["id"]+".TextGrid")
    if not grid.exists():
        return False
    phones = read_tier(grid, "phones")
    words = read_tier(grid, "words")
    edges = {round(a, 3) for a, b, w in words if w}
    labels = [phone(p) or "?" for a, b, p in phones]
    if len(labels) < 8:
        return False
    start = round(row["offset_seconds"]*RATE)
    raw = load_pcm(root/"decoded", row["track"], _CACHE)
    x = raw[start:start+round(row["duration"]*RATE)]
    x = resample_poly(x.astype(np.float32)/32768, 160, 441)
    n = min(len(x)//HOP, round(100*phones[-1][1]))
    if n < 160:
        return False
    x = x[:n*HOP]
    pitch = parselmouth.Sound(x, SR).to_pitch(.01, 85, 420)
    t = (np.arange(n)+.5)/100
    ix = np.rint((t-pitch.x1)/pitch.dx).astype(int)
    f0 = pitch.selected_array["frequency"][ix.clip(0, pitch.n_frames-1)]
    idx = np.searchsorted([b for a,b,p in phones], t).clip(max=len(labels)-1)
    onset = [int(round(a, 3) in edges and p != SILENCE)
             for (a,b,_),p in zip(phones, labels, strict=True)]
    np.savez(out/(row["id"]+".npz"), x=x, f0=f0.astype(np.float32),
             labels=labels, onset=onset, idx=idx)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    rows = json.loads((args.root/"clips.json").read_bytes())
    for row in rows:
        check(row)
    args.output.mkdir()
    np.random.default_rng(320).shuffle(rows)
    count = 0
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, ok in enumerate(pool.map(partial(prepare, root=args.root, out=args.output), rows)):
            count += ok
            if i%250 == 0:
                print(i+1, count, flush=True)
    print(len(rows), count)
