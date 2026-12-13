#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Estimate how well parallel BP12 settings transfer across development passages."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter

from experiments.archive.bank import RATE

from experiments.archive.filter_path import states
from experiments.archive.measure_bend_spectrum import aligned, shape
from experiments.archive.speech_filter import coefficients


def predict(cases, keys, errors):
    """Choose controls by mean distance on other passages, falling back to dry."""
    choices = np.zeros(len(keys), dtype=int)
    for key in set(keys):
        indices = np.flatnonzero([k == key for k in keys])
        for case in set(cases[indices]):
            test = cases[indices] == case
            if not test.all():
                choices[indices[test]] = errors[indices[~test]].mean(axis=0).argmin()
    return choices


def distances(reference, positions, pcm, centres, controls):
    target = shape(reference, positions)
    result = []
    previous = None
    for cutoff, resonance, level in controls:
        if level == 0:
            mixed = pcm
        else:
            if previous != (cutoff, resonance):
                b, a = coefficients(int(cutoff), int(resonance))
                wet = lfilter(b, a, pcm)
                previous = cutoff, resonance
            mixed = pcm + (wet-pcm)*(level/128)
        result.append((target-shape(mixed, centres)).std(axis=1))
    return np.stack(result, axis=1)


def compare_renders(bank, run, variant, family, other_run, other_variant):
    """Use unchanged dry phone centres for paired, peak-normalized renders."""
    rows = []
    for case, _, _, ref, a, _, _, _, b in aligned(bank, run, variant, phone_family=family):
        if not case.startswith("06-"):
            raise ValueError("Use chapter 6 development passages only")
        target = shape(ref, a)
        columns = []
        size = None
        for folder, name in ((run, variant), (other_run, other_variant)):
            rate, pcm = wavfile.read(folder/"clips"/f"{case}--{name}.wav")
            if rate != RATE or pcm.ndim != 1 or (size is not None and size != len(pcm)):
                raise ValueError("Expected paired mono renders with identical timing")
            size = len(pcm)
            columns.append((target-shape(pcm, b)).std(axis=1))
        rows.append(np.stack(columns, axis=1))
    dry, wet = np.vstack(rows).T
    return dict(centres=len(dry), dry_db=float(np.median(dry)), wet_db=float(np.median(wet)),
                mean_change_db=float(np.mean(wet-dry)), improved=int(sum(wet<dry)),
                worse=int(sum(wet>dry)))


def report(bank, run, variant, phone_family="V"):
    controls = np.unique(states(32)[0], axis=0)
    controls = np.vstack(([64, 18, 0], controls[controls[:, 2] > 0]))
    if phone_family != "V":
        # Extend the search into the treble for noise and release bursts.
        extra = [(c, r, m) for c in range(112, 125, 4) for r in (18, 38) for m in (16, 32)]
        controls = np.vstack((controls, extra))
    cases, phones, directions, blocks = [], [], [], []
    for case, labels, bends, ref, a, _, _, played, b in aligned(bank, run, variant, phone_family=phone_family):
        if not case.startswith("06-"):
            raise ValueError("Use chapter 6 development passages only")
        cases.extend([case]*len(labels))
        phones.extend(labels)
        directions.extend(np.digitize(bends, [-100, 100]))
        blocks.append(distances(ref, a, played, b, controls))
    if len(set(cases)) < 2:
        raise ValueError("Need at least two development passages with aligned phones")
    errors = np.vstack(blocks)
    dry = errors[:, 0]
    best = controls[errors.mean(axis=0).argmin()].tolist()
    result = dict(passages=len(set(cases)), best_fixed=best, family=phone_family, centres=len(dry), dry_db=float(np.median(dry)))
    for name, keys in (("global", [0]*len(cases)), ("bend", directions),
                       ("phone", phones), ("both", list(zip(phones, directions, strict=True)))):
        chosen = predict(np.asarray(cases), keys, errors)
        values = errors[np.arange(len(cases)), chosen]
        result[name] = dict(wet=int(np.count_nonzero(chosen)), median_db=float(np.median(values)),
                            mean_change_db=float(np.mean(values-dry)),
                            improved=int(np.sum(values < dry)), worse=int(np.sum(values > dry)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("variant")
    parser.add_argument("--family", choices=("V", "N", "C", "F"), default="V")
    parser.add_argument("--compare", nargs=2, metavar=("RUN", "VARIANT"))
    args = parser.parse_args()
    inputs = args.bank, args.run, args.variant, args.family
    if args.compare:
        result = compare_renders(*inputs, Path(args.compare[0]), args.compare[1])
    else:
        result = report(*inputs)
    print(json.dumps(result, indent=2))
