#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare consecutive voiced word pitches on common aligned text only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def common_pitch(tracks):
    """Use only timeline points voiced in the original and every replay."""
    mask = np.isfinite(tracks).all(axis=0)
    if not mask.any():
        return [None]*len(tracks)
    return np.median(np.asarray(tracks)[:,mask], axis=1).tolist()


def shared_rows(folders):
    from experiments.evaluation.compare_book import audio, slice_audio, spectral_measure
    tables = []
    for folder in folders:
        with (folder/"result/words.csv").open(newline="") as stream:
            tables.append({(r["case"],int(r["index"])):r for r in csv.DictReader(stream)})
    current = None
    for key in sorted(set.intersection(*(set(table) for table in tables))):
        rows = [table[key] for table in tables]
        if any(len({row[k] for row in rows}) != 1
               for k in ("word","original_start","original_end")):
            raise ValueError("Different reference word alignments")
        case = key[0]
        if case != current:
            ref = audio(folders[0]/"clips"/f"{case}--original.wav")
            for folder in folders[1:]:
                if not np.array_equal(ref,audio(folder/"clips"/f"{case}--original.wav")):
                    raise ValueError("Different reference PCM")
            samples = [ref]+[audio(folder/"clips"/f"{case}--{r['variant']}.wav")
                             for r,folder in zip(rows,folders,strict=True)]
            current = case
        pitch = []
        for i,(signal,row) in enumerate(zip(samples,[rows[0],*rows],strict=True)):
            prefix = "original_" if not i else "generated_"
            span = slice_audio(signal,float(row[prefix+"start"]),float(row[prefix+"end"]))
            pitch.append(spectral_measure(span)[1])
        ref_hz,*rendered = common_pitch(pitch)
        for row,hz in zip(rows,rendered,strict=True):
            row.update(original_pitch_hz=ref_hz,generated_pitch_hz=hz)
        yield rows


def steps(rows):
    result = {}
    previous = {}
    for row in rows:
        case = row["case"]
        left = previous.get(case)
        previous[case] = row
        if not left or int(left["index"])+1 != int(row["index"]):
            continue
        if not all(r[k] for r in (left,row) for k in ("original_pitch_hz","generated_pitch_hz")):
            continue
        key = (case,int(row["index"]),left["word"],row["word"])
        if key in result:
            raise ValueError("Duplicate word boundary")
        result[key] = tuple(1200*np.log2(float(row[k])/float(left[k]))
                            for k in ("original_pitch_hz","generated_pitch_hz"))
    return result


def compare(runs):
    shared = sorted(set.intersection(*(set(run) for run in runs)))
    if not shared:
        raise ValueError("No common voiced word pairs")
    reference = np.array([runs[0][k][0] for k in shared])
    strong = abs(reference)>=100
    summary = []
    for run in runs:
        ref, synth = np.array([run[k] for k in shared]).T
        if not np.array_equal(ref,reference):
            raise ValueError("Word pairs have different reference pitches")
        summary.append(dict(pairs=len(ref),distinct=int(strong.sum()),
                            reference_median=round(float(np.median(abs(ref))),2),
                            generated_median=round(float(np.median(abs(synth))),2),
                            median_error=round(float(np.median(abs(ref-synth))),2),
                            direction=round(float(np.mean(ref[strong]*synth[strong]>0)),4)
                            if strong.any() else None))
    return summary


def shared_vowels(folders):
    from experiments.archive.measure_vowels import measure, summarize

    sets = []
    for folder in folders:
        with (folder/"result/words.csv").open(newline="") as stream:
            variants = {row["variant"] for row in csv.DictReader(stream)}
        if len(variants) != 1:
            raise ValueError("Expected one variant per run")
        vowels = {}
        measure(folder, variants.pop(), vowels)
        sets.append(vowels)
    keys = sorted(set.intersection(*(set(group) for group in sets)))
    if not keys or any(group[k][0]!=sets[0][k][0] for group in sets for k in keys):
        raise ValueError("Expected matching reference vowels")
    return [summarize([group[k] for k in keys]) for group in sets]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",nargs="+",type=Path)
    parser.add_argument("--vowels",action="store_true")
    args = parser.parse_args()
    runs = [steps(rows) for rows in zip(*shared_rows(args.runs),strict=True)]
    if not runs:
        raise ValueError("Missing shared words")
    reports = compare(runs)
    if args.vowels:
        for report, group in zip(reports,shared_vowels(args.runs),strict=True):
            report["vowels"] = group
    for folder, report in zip(args.runs,reports,strict=True):
        print(folder.name,json.dumps(report))
