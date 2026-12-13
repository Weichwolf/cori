#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Find inter-word transitions still split immediately beside a word boundary."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from inference.frontend.text import SILENCE, VOWELS, SONORANTS, WORD, chunks
from experiments.archive.expressive_midi import Expression
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import Voice, read_voice
from inference.frontend.lexicon import read_lexicon


def spans(sequence):
    i = 0
    for unit,fallback in sequence:
        if unit.get("nucleus"):
            continue
        if fallback:
            i += int(unit["phones"][0]==SILENCE)
            continue
        j = i+len(unit["phones"])-1
        yield i,j
        i = j


class Links(Expression):
    def __init__(self,bank,source,inventory):
        super().__init__(bank,source)
        self.inventory = inventory
        self.counts = Counter()
        self.missing = Counter()
        self.summary = Counter()
        self.trace = None

    def lengthen(self, sequence, phones, durations, words, goals=None):
        chosen = super().lengthen(sequence,phones,durations,words,goals)
        self.counts.update(u["file"] for u,_ in chosen)
        intervals = list(spans(chosen))
        voiced = VOWELS|SONORANTS
        for (start,end,word),(first,last,after) in zip(words,words[1:]):
            self.summary["links"] += 1
            a,b = end-1,first+1
            full = any(l<=start and r>=last for l,r in intervals)
            if full:
                self.summary["whole_words"] += 1
            continuous = any(l<=a and r>=b for l,r in intervals)
            if self.trace is not None:
                self.trace.append((word,after,continuous))
            if continuous:
                self.summary["connected"] += 1
                continue
            if any(tuple(phones[l:r+1]) in self.inventory for l in range(max(0,b-6),a+1)
                   for r in range(b,min(l+7,len(phones)))):
                self.summary["available_but_split"] += 1
            # Include the phones either side in a single recording. The
            # two boundary phones are then both internal to that recording.
            labels = tuple(phones[a:b+1])
            if SILENCE not in labels and labels not in self.inventory:
                self.missing[labels] += 1
                if all(p[0] in voiced for p in labels[1:3]):
                    self.summary["missing_voiced"] += 1
        if self.trace is not None and words:
            self.trace.append((words[-1][2],None,False))
        return chosen


def observe(args):
    source,rows = args
    bank = read_voice(source)
    voice = Voice(bank,read_lexicon(source/"pronunciation.dict"))
    voice.expression = links = Links(bank,source,voice.inventory)
    known = voice.lexicon.keys() | bank["observed_pronunciations"].keys()
    for row in rows:
        if all(word in known for word in WORD.findall(chunks(row["text"]))):
            voice.plan(row["text"])
            links.summary["texts"] += 1
    return links.summary,links.missing,links.counts


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("corpus","bank","output"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--jobs",type=int,default=2)
    args = parser.parse_args()
    rows = json.loads((args.corpus/"clips.json").read_bytes())
    if not rows or any(r["role"]!="inventory" or r["track"] in RESERVED for r in rows):
        parser.error("Expected inventory texts only")
    summary,missing,counts = Counter(),Counter(),Counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for stats,pairs,usage in pool.map(observe,[(args.bank,rows[i::args.jobs]) for i in range(args.jobs)]):
            summary.update(stats)
            missing.update(pairs)
            counts.update(usage)
    print(summary,missing.most_common(8))
    with args.output.open("x") as stream:
        json.dump(dict(summary=summary,counts=counts,missing=sorted(missing.items()),
                       tracks=sorted({r["track"] for r in rows})),stream,ensure_ascii=False)
