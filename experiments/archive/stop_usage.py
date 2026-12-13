#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Count recorded releases selected at word-initial voiceless stops."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

from inference.frontend.text import SILENCE, VOWELS, WORD, chunks
from experiments.archive.expressive_midi import Expression
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import Voice, read_voice
from inference.frontend.lexicon import read_lexicon

STOPS = frozenset(("p","t","k"))


def positions(sequence, words, aspirated):
    starts = {i for i,end,word in words if end>i and word in aspirated}
    offset = 0
    for j,(unit,fallback) in enumerate(sequence):
        labels = unit["phones"]
        if fallback:
            offset += int(labels[0]==SILENCE)
        elif not unit.get("nucleus"):
            if offset in starts and labels[0] in STOPS and labels[1][0] in VOWELS:
                yield j
            offset += len(labels)-1


class StopUsage(Expression):
    def __init__(self, bank, directory):
        super().__init__(bank,directory)
        self.aspirated = set()
        read_lexicon(directory/"pronunciation.dict",aspirated=self.aspirated)
        self.uses = Counter()
        self.initial = Counter()

    def lengthen(self, sequence, phones, durations, words, goals=None):
        result = super().lengthen(sequence,phones,durations,words,goals)
        self.uses.update(u["file"] for u,_ in result)
        self.initial.update(result[j][0]["file"] for j in positions(result,words,self.aspirated))
        return result


def observe(args):
    directory,rows = args
    bank = read_voice(directory)
    voice = Voice(bank,read_lexicon(directory/"pronunciation.dict"))
    voice.expression = StopUsage(bank,directory)
    known = voice.lexicon.keys() | bank["observed_pronunciations"].keys()
    used = 0
    for row in rows:
        if all(w in known for w in WORD.findall(chunks(row["text"]))):
            voice.plan(row["text"])
            used += 1
    return used,voice.expression.uses,voice.expression.initial


def train(corpus,directory,jobs):
    rows = json.loads((corpus/"clips.json").read_bytes())
    if not rows or any(row["role"]!="inventory" or row["track"] in RESERVED for row in rows):
        raise ValueError("Expected inventory chapters only")
    clips = 0
    counts,initial = Counter(),Counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for n,uses,starts in pool.map(observe,[(directory,rows[i::jobs]) for i in range(jobs)]):
            clips += n
            counts.update(uses)
            initial.update(starts)
    return dict(clips=clips,counts=counts,initial=initial)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("corpus","directory","output"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--jobs",type=int,default=2)
    args = parser.parse_args()
    result = train(args.corpus,args.directory,args.jobs)
    print(result["clips"],sum(result["initial"].values()),len(result["initial"]))
    with args.output.open("x") as stream:
        json.dump(result,stream,sort_keys=True)
