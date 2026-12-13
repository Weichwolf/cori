#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare pitch resets across identical text boundaries and shared voiced words."""

import argparse
import csv
from pathlib import Path

import numpy as np

from inference.frontend.text import WORD
from inference.frontend.lexicon import phrase_parts


def readings(run):
    with (run/"result/words.csv").open() as f:
        return {(r["case"],int(r["index"])):r for r in csv.DictReader(f)}


def compare(model,runs):
    data = [readings(path) for path in runs]
    resets,words = [],[]
    for case in sorted({name for name,_ in data[0]}):
        label, = (runs[0]/"synth/cori").glob(case+"--*.lab")
        parts = phrase_parts(label.read_text(),model["linked_commas"],model["trailing_commas"])
        pos = 0
        previous = None
        for part in parts:
            tokens = WORD.findall(part)
            if not tokens:
                continue
            aligned = []
            for i,word in enumerate(tokens):
                key = case,pos+i
                if not all(key in run for run in data):
                    continue
                rows = [run[key] for run in data]
                if any(row["word"]!=word for row in rows):
                    raise ValueError("Word indexing differs between text and aligned performance")
                pitches = [rows[0]["original_pitch_hz"],*(r["generated_pitch_hz"] for r in rows)]
                if all(pitches):
                    aligned.append((i,1200*np.log2(np.asarray(pitches,float))))
            if aligned:
                words.extend(p for _,p in aligned)
                if previous is not None and aligned[0][0]<2:
                    resets.append(aligned[0][1]-previous)
            previous = aligned[-1][1] if aligned and aligned[-1][0]>=len(tokens)-2 else None
            pos += len(tokens)
    for name,values in (("word",words),("reset",resets)):
        if not values:
            raise ValueError("Missing shared voiced measurements")
        x = np.stack(values)
        error = abs(x[:,1:]-x[:,0,None])
        print(name,len(x),"median / mean cents",np.median(error,axis=0).round(2),
              error.mean(axis=0).round(2))


if __name__=="__main__":
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank",type=Path)
    parser.add_argument("runs",type=Path,nargs="+")
    args = parser.parse_args()
    compare(json.loads((args.bank/"phrase-model.json").read_bytes()),args.runs)
