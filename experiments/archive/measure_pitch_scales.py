#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare motion at the same physical time scales in matched vowel centres."""

import argparse
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from experiments.archive.measure_bend_spectrum import vowels
from experiments.archive.pitch_feedback import contour


def curves(directory, stem):
    rate, pcm = wavfile.read(directory/"clips"/(stem+".wav"))
    if rate != RATE or pcm.ndim != 1:
        raise ValueError("Expected mono bank-rate audio")
    labels = vowels(directory/"grids"/(stem+".TextGrid"))
    offsets = np.rint(np.arange(-10, 11)*.004*RATE).astype(int)
    indices = np.array([c for _, c, _ in labels])[:, None]+offsets
    result = np.empty(indices.size)
    for i in range(0, indices.size, 128):
        result[i:i+128] = contour(pcm, indices.ravel()[i:i+128])[0]
    return labels, result.reshape(indices.shape)


def matched(directory, variant):
    rows = {}
    for path in sorted((directory/"clips").glob("*--"+variant+".wav")):
        case = path.stem.split("--")[0]
        ref, left = curves(directory, case+"--original")
        syn, right = curves(directory, path.stem)
        matcher = SequenceMatcher(None, [x[0] for x in ref], [x[0] for x in syn], autojunk=False)
        for i, j, n in matcher.get_matching_blocks():
            for k in range(n):
                rows[case, i+k] = (min(ref[i+k][2], syn[j+k][2]), left[i+k], right[j+k])
    return rows


def motion(data, width):
    window = data[:, :, 10-width:11+width]
    valid = np.all(np.abs(np.diff(window, axis=2)) < 180, axis=(1, 2))
    points = window[valid, :, ::width]
    return abs(points[:, :, 2]-points[:, :, 0]), abs(np.diff(points, 2, axis=2)[:, :, 0])


def report(studies):
    keys = sorted(set.intersection(*(set(s) for s in studies)))
    for width in (1, 2, 3, 5, 7, 10):
        data = [[studies[0][k][1], *(s[k][2] for s in studies)] for k in keys
                if min(s[k][0] for s in studies) >= .024+.008*width]
        if not data:
            continue
        moves, turns = motion(np.asarray(data), width)
        if len(moves):
            print(8*width, "ms", len(moves), "movement", np.median(moves, axis=0).round(2),
                  "curvature", np.median(turns, axis=0).round(2),
                  "p90", np.percentile(turns, 90, axis=0).round(2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", action="append", nargs=2, required=True)
    args = parser.parse_args()
    report([matched(Path(run), variant) for run, variant in args.entry])
