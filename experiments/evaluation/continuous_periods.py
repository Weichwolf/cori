# SPDX-License-Identifier: GPL-3.0-only
"""Verify exact PCM outside continuous quote gaps and evaluate the edited gaps."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.evaluation.quoted_periods import summary
from experiments.evaluation.willows_score import verified_render
from experiments.neural.turn_score import spans
from inference.frontend.clauses import clauses
from inference.models.reading_turns import seams
from inference.models.vocoder import STEP

MODELS = ["baseline", "fixed", "context", "quiet"]


def locations(text):
    ends = np.cumsum([len(w) for w, _ in clauses(text, complete=True)])
    return [int(ends[i]) for i, _, _ in seams(text, continuous=True)]


def extract(stream, positions):
    """Keep even the unedited silences in the exact PCM comparison."""
    ids, active, pcm, _, _ = stream
    pieces, gaps = [], {}
    start = 0
    for pos in positions:
        left = (np.flatnonzero(active & (ids < pos))[-1]+1)*STEP
        right = np.flatnonzero(active & (ids >= pos))[0]*STEP
        pieces.append(pcm[start:left])
        gaps[pos] = pcm[left:right]
        start = right
    pieces.append(pcm[start:])
    return pieces, gaps


def retained(gaps):
    """Energy relative to the original interior after excluding 80 ms per edge."""
    margin = 7*STEP
    energy = np.array([np.square(x[margin:-margin].astype(float)).sum() for x in gaps])
    return (10*np.log10((energy+1)/(energy[0]+1))).tolist()


def collect(root, edition):
    frozen = root/(edition+"-frozen")
    texts = json.loads((frozen/"text.json").read_bytes())
    if verified_render(frozen, texts) != MODELS:
        raise ValueError("Expected the four streaming readers")
    power = {}
    losses = []
    for key, (_, _, text, _) in texts.items():
        positions = locations(text)
        streams = [spans(frozen/name, key, 1) for name in MODELS]
        chunks = [extract(stream, positions) for stream in streams]
        _, active, pcm, _, _ = streams[0]
        speech = pcm.reshape(-1, STEP)[active]
        mean_power = np.square(speech.astype(float)).mean()
        for pieces in zip(*(c[0] for c in chunks), strict=True):
            if any(not np.array_equal(pieces[0], piece) for piece in pieces[1:]):
                raise ValueError(f"Changed PCM outside target gaps in {key}")
        for pos in positions:
            signals = [c[1][pos] for c in chunks]
            if len(signals[2]) != len(signals[3]):
                raise ValueError("Quiet edit changed predicted gap duration")
            power[key, pos] = retained(signals)
            # Normalize net power removed by the duration removed. Includes
            # the effect of the fade and does not classify breathing.
            if len(signals[0]) > len(signals[2]):
                energy = np.array([np.square(x.astype(float)).sum() for x in signals])
                removed = (energy[0]-energy[2:])/(len(signals[0])-len(signals[2]))
                losses.append(10*np.log10(removed.clip(min=1)/mean_power))
    print(edition, len(power), "eligible gaps checked for exact surrounding PCM")
    if losses:
        print("shortened", len(losses), "net power removed vs speech dB, median and max",
              np.percentile(losses, [50, 100], axis=0).round(1))
    scores = json.loads((root/(edition+"-scored")/"scores.json").read_bytes())
    if scores["models"] != MODELS:
        raise ValueError("Unexpected scoring order")
    for row in scores["results"]:
        key = row["key"]
        wanted = set(locations(texts[key][2]))
        for gap in row["sentence_gaps"]:
            at = gap["at"]
            if at in wanted:
                wanted.remove(at)
                yield dict(key=key, energy=power[key, at], **gap)
        if wanted:
            raise ValueError("Missing scored gap")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    pooled = []
    for edition in ("moving-pictures", "secret-agent", "scarlet-letter"):
        rows = list(collect(root, edition))
        if rows:
            summary(rows, last="quiet")
        pooled.extend(rows)
    (root/"gaps.json").write_text(json.dumps(pooled, indent=2))
    summary(pooled, last="quiet")
    db = np.array([r["energy"] for r in pooled])
    print("interior energy change dB", np.median(db, 0).round(2), "below -6 dB", (db < -6).sum(0))
