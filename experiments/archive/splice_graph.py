#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit endpoint spectra to neighboring samples selected by the text compiler."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from inference.frontend.text import VOWELS, WORD, chunks
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import Voice, read_voice
from inference.frontend.lexicon import read_lexicon


def pairs(batch):
    directory,texts = batch
    bank = read_voice(directory)
    voice = Voice(bank,read_lexicon(directory/"pronunciation.dict"))
    known = voice.lexicon.keys() | bank["observed_pronunciations"].keys()
    counts = Counter()
    used = 0
    for text in texts:
        if not set(WORD.findall(chunks(text)))<=known:
            continue
        used += 1
        events = voice.plan(text)["events"]
        for left,right in zip(events,events[1:]):
            label = right["phones"][0]
            if label[0] not in VOWELS or label!=left["phones"][-1]:
                continue
            if left["at"]+left["stop"]!=right["at"]+right["centre"]:
                continue
            counts[left["file"],right["file"]] += 1
    return used,counts


def learn(corpus,bank,jobs):
    rows = json.loads((corpus/"clips.json").read_bytes())
    if not rows or any(r["role"]!="inventory" or r["track"] in RESERVED for r in rows):
        raise ValueError("Expected inventory chapters only")
    texts = [r["text"] for r in rows if r["track"]<=30]
    counts = Counter()
    total = 0
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for used,edges in pool.map(pairs,[(bank,texts[i::jobs]) for i in range(jobs)]):
            counts.update(edges)
            total += used
    print(total,"texts",len(counts),"pairs",counts.total(),"joins")
    return [[a,b,n] for (a,b),n in sorted(counts.items())]


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","bank","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--jobs",type=int,default=3)
    args = parser.parse_args()
    data = learn(args.corpus,args.bank,args.jobs)
    with args.output.open("x") as stream:
        json.dump(data,stream,separators=(",",":"))
