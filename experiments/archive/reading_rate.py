#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Calibrate the text-side phone clock on aligned inventory MIDI replay."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median


def scale(model,lengths):
    factor = model["factor"]
    if not math.isfinite(factor) or not .8<=factor<=1.25:
        raise ValueError("Expected a bounded reading rate")
    return [lengths[0],*(max(1,round(k*factor)) for k in lengths[1:-1]),lengths[-1]]


def train(folder):
    from experiments.archive.fit_pcm import inventory

    rows = inventory(folder)
    groups = defaultdict(list)
    with (folder/"clean/result/words.csv").open() as f:
        for r in csv.DictReader(f):
            if r["variant"]!="inventory":
                raise ValueError("Expected only inventory replay")
            groups[r["case"]].append(r)
    if set(groups)!={r["id"] for r in rows}:
        raise ValueError("Unexpected calibration cases")
    ratios = []
    for records in groups.values():
        def duration(which):
            return sum(float(r[which+"_end"])-float(r[which+"_start"]) for r in records)
        ratios.append(duration("original")/duration("generated"))
    return dict(tracks=sorted({r["track"] for r in rows}),factor=round(median(ratios),4))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("folder","source","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--strength",type=float,default=1.)
    args = cli.parse_args()
    if not 0<=args.strength<=1:
        cli.error("Expected strength in [0,1]")
    model = json.loads((args.source/"phrase-model.json").read_bytes())
    model["reading_rate"] = train(args.folder)
    rate = model["reading_rate"]
    rate["factor"] = round(rate["factor"]**args.strength,4)
    print(rate)
    with args.output.open("x") as f:
        json.dump(model,f,ensure_ascii=False,separators=(",",":"))
