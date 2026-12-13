#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Estimate the duration of the last vowel in multisyllabic clause endings."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from experiments.archive.bank import RATE
from inference.frontend.text import WORD
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.measure_vowel_timing import aligned
from inference.frontend.lexicon import phrase_parts


def train(corpus):
    rows = json.loads((corpus/"clips.json").read_bytes())
    if not rows or any(c["track"] in EXCLUDED or c["role"]!="inventory" for c in rows):
        raise ValueError("Expected inventory chapters only")
    samples = defaultdict(list)
    tracks = set()
    for row in rows:
        if row["track"]>=100:
            continue
        words = [(word,i==len(tokens)-1) for part in phrase_parts(row["text"])
                 if (tokens:=WORD.findall(part)) for i,word in enumerate(tokens)]
        spans = list(aligned(corpus/"textgrids"/(row["id"]+".TextGrid")))
        if [w for w,_ in spans]!=[w for w,_ in words]:
            continue
        tracks.add(row["track"])
        for (_,end),(_,vowels) in zip(words,spans,strict=True):
            if end and len(vowels)>1:
                label,ms = vowels[-1]
                samples[label].append(ms)
    durations = {p:round(median(v)) for p,v in sorted(samples.items()) if len(v)>=25}
    if not durations:
        raise ValueError("No eligible final vowels")
    return dict(tracks=sorted(tracks),ms=durations)


def bonus(model,label,measured,extra):
    """Reward only the reduction in absolute timing error for an eligible hold."""
    ms = model["ms"].get(label)
    if ms is None:
        return 0.
    if type(ms) is not int or not 0<ms<=1000:
        raise ValueError("Invalid final vowel duration")
    missing = ms*.001*RATE-measured
    return max(0.,abs(missing)-abs(missing-extra))/(.05*RATE)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("corpus",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    model = train(args.corpus)
    with args.output.open("x") as f:
        json.dump(dict(final_hold=model),f,ensure_ascii=False,separators=(",",":"))
