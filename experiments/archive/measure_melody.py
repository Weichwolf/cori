#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare text-only word pitch predictions with replay and reference pitch."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.archive.phrase_pitch import CENTER_HZ, predict


def measure(rows,labels,model,variant):
    plans = {}
    values = []
    for row in rows:
        if row["variant"]!=variant:
            continue
        case = row["case"]
        if case not in plans:
            text = (labels/f"{case}--{variant}.lab").read_text()
            plans[case] = list(predict(text,model))
        word,hz = plans[case][int(row["index"])]
        if word!=row["word"]:
            raise ValueError(f"Word mismatch in {case}: {word} versus {row['word']}")
        if row["original_pitch_hz"] and row["generated_pitch_hz"]:
            values.append((hz,float(row["generated_pitch_hz"]),float(row["original_pitch_hz"])))
    if not values:
        raise ValueError("No comparable words")
    cents = 1200*np.log2(np.asarray(values)/CENTER_HZ)
    cents[:,0] *= model.get("pitch_span",1.)
    names = ("plan","replay","original")
    return dict(words=len(values),
                spread_cents=dict(zip(names,cents.std(axis=0).round(2).tolist())),
                median_absolute_cents={f"{names[a]}_vs_{names[b]}":
                    round(float(np.median(abs(cents[:,a]-cents[:,b]))),2)
                    for a,b in ((0,1),(0,2),(1,2))})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("variant")
    args = parser.parse_args()
    model = json.loads((args.bank/"phrase-model.json").read_bytes())
    with (args.evaluation/"result/words.csv").open(newline="") as stream:
        print(json.dumps(measure(csv.DictReader(stream),args.evaluation/"synth/cori",
                                 model,args.variant),indent=2))
