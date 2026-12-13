#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Check changes of aligned word lengths against nearby rendered waveforms."""

import argparse
import csv
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.signal import correlate

from experiments.archive.bank import RATE
from experiments.evaluation.compare_book import audio


def locate(source, target, centre, expected):
    """Find a unique 120 ms waveform match around the proposed new boundary."""
    half = round(.060*RATE)
    radius = round(.250*RATE)
    left = max(0, centre-half)
    right = min(len(source), centre+half)
    x = source[left:right]
    if len(x) < half:
        return None
    a = max(0, expected-(centre-left)-radius)
    b = min(len(target), expected+(right-centre)+radius)
    y = target[a:b]
    power = x@x
    if len(y) < len(x) or power < len(x)*1e-6:
        return None
    energy = np.r_[0., np.cumsum(y*y)]
    norm = np.sqrt(power*np.maximum(energy[len(x):]-energy[:-len(x)], 1e-16))
    score = correlate(y, x, mode="valid", method="fft")/norm
    k = int(score.argmax())
    # A voice period is often ambiguous. Reject a second plausible match
    # outside that neighbourhood, for example in a held or repeated sample.
    margin = round(.012*RATE)
    runner = max(score[:max(0,k-margin)].max(initial=0), score[k+margin:].max(initial=0))
    if score[k] < .85 or score[k]-runner < .10:
        return None
    return a+k+centre-left, float(score[k])


def displacement(x, y, a, b):
    hit = locate(x, y, a, b)
    if hit is None:
        return None
    c, confidence = hit
    reverse = locate(y, x, c, a)
    if reverse is None or abs(reverse[0]-a) > .001*RATE:
        return None
    return c-a, min(confidence, reverse[1])


def rows(directory):
    with (directory/"result/words.csv").open() as stream:
        return list(csv.DictReader(stream))


def compare(first, second):
    left, right = rows(first), rows(second)
    keys = ("case", "index", "word", "original_start", "original_end")
    if not left or len(left) != len(right) or any(
            a[k] != b[k] for a,b in zip(left,right) for k in keys):
        raise ValueError("Expected the same reference words and intervals")
    for case, pairs in groupby(zip(left,right), key=lambda pair:pair[0]["case"]):
        pairs = list(pairs)
        x, y = [audio(folder/"clips"/(case+"--"+row["variant"]+".wav"))
                for folder,row in zip((first,second),pairs[0],strict=True)]

        @lru_cache(maxsize=None)
        def match(a,b):
            return displacement(x,y,a,b)

        for a,b in pairs:
            aligned = float(b["duration_difference_ms"])-float(a["duration_difference_ms"])
            record = dict(case=case, index=a["index"], word=a["word"], aligned_ms=aligned,
                          waveform_ms=None, disagreement_ms=None, min_correlation=None)
            start,end = [match(round(float(a[k])*RATE),round(float(b[k])*RATE))
                         for k in ("generated_start", "generated_end")]
            if start and end:
                change = (end[0]-start[0])*1000/RATE
                record.update(waveform_ms=round(change,2), disagreement_ms=round(aligned-change,2),
                              min_correlation=round(min(start[1],end[1]),4))
            yield record


def summary(records):
    valid = [r for r in records if r["waveform_ms"] is not None]
    changed = [r for r in records if abs(r["aligned_ms"])>=30]
    paired = [r for r in valid if abs(r["aligned_ms"])>=30]
    suspect = [r for r in valid if abs(r["disagreement_ms"])>=30]
    return dict(words=len(records), comparable=len(valid), aligned_change_ge30=len(changed),
                comparable_change_ge30=len(paired), disagreement_ge30=len(suspect),
                stable_audio_with_change=sum(abs(r["waveform_ms"])<=5 for r in paired))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first",type=Path)
    parser.add_argument("second",type=Path)
    parser.add_argument("--csv",type=Path)
    args = parser.parse_args()
    records = list(compare(args.first,args.second))
    print(summary(records))
    if args.csv:
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
