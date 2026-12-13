#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Recover dark lateral allophones lost when compiling the phone inventory."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, phone
from training.corpus.alignment_io import read_tier
from training.corpus.corpus_split import EXCLUDED


def labels(corpus,units,target="l"):
    rows = json.loads((corpus/"clips.json").read_bytes())
    if not rows or any(r["role"]!="inventory" or r["track"] in EXCLUDED for r in rows):
        raise ValueError("Expected inventory chapters")
    waiting = defaultdict(list)
    for i,u in enumerate(units):
        if u["track"] in EXCLUDED:
            raise ValueError("Reserved bank source")
        if target in u["phones"]:
            waiting[u["track"]].append((i,u))
    tags = {}
    for row in rows:
        start = round(row["offset_seconds"]*RATE)
        end = start+round(row["duration"]*RATE)
        pending = [(i,u) for i,u in waiting[row["track"]] if start<=u["source_start"]<end]
        if not pending:
            continue
        grid = corpus/"textgrids"/(row["id"]+".TextGrid")
        seq = [(start+round(a*RATE),start+round(b*RATE),p) for a,b,p in read_tier(grid,"phones")]
        for i,u in pending:
            for j,(a,b,_) in enumerate(seq):
                if a<=u["source_start"]<b:
                    raw = [p for _,_,p in seq[j:j+len(u["phones"])]]
                    if list(map(phone,raw))==u["phones"]:
                        tags[i] = raw
                    break
    if len(tags)!=sum(map(len,waiting.values())):
        raise ValueError(f"Incomplete source labels for {target}")
    return tags


def encode(tags,target="ɫ"):
    return {str(i):sum(1<<j for j,p in enumerate(raw) if p==target)
            for i,raw in sorted(tags.items()) if target in raw}


def mismatch(unit,phones,index,boundaries):
    """Score dark /l/ before a same-word vowel or clear /l/ in a coda."""
    total = 0
    for j,dark in unit["laterals"]:
        i = index+j
        coda = i in boundaries or i+1>=len(phones) or phones[i+1][0] not in VOWELS
        if dark!=coda:
            total += .5 if j in (0,len(unit["phones"])-1) else 1.
    return total


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","bank","output"):
        cli.add_argument(name,type=Path)
    args = cli.parse_args()
    units = json.loads((args.bank/'bank.json').read_bytes())["units"]
    tags = labels(args.corpus,units)
    print(len(tags),"recordings,",len(encode(tags)),"with dark laterals")
    with args.output.open("x") as out:
        json.dump(encode(tags),out,separators=(",",":"))
