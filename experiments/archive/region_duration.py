#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Estimate playback duration requests for recorded transitions using inventory text."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from inference.frontend.text import SILENCE, WORD, chunks
from experiments.archive.expressive_midi import Expression
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import Voice, read_voice
from inference.frontend.lexicon import read_lexicon


class InventoryExpression(Expression):
    """Collect requests after the compiler has exposed any internal vowels."""

    def __init__(self, bank, directory):
        super().__init__(bank,directory)
        self.observations = defaultdict(list)

    def lengthen(self, sequence, phones, durations, words, goals=None):
        sequence = super().lengthen(sequence, phones, durations, words, goals)
        offset = 0
        for unit, fallback in sequence:
            if fallback:
                offset += int(unit["phones"][0] == SILENCE)
            elif not unit.get("nucleus"):
                end = offset+len(unit["phones"])-1
                if not unit.get("lexemes") and SILENCE not in unit["phones"]:
                    if list(phones[offset:end+1]) != unit["phones"]:
                        raise ValueError("Phone and region offsets disagree")
                    targets = np.array(durations[offset:end+1], dtype=float)
                    targets[[0,-1]] *= .5
                    self.observations[unit["file"]].append(targets)
                offset = end
        if offset != len(phones)-1:
            raise ValueError("Incomplete training plan")
        return sequence


def observe(args):
    directory, rows = args
    bank = read_voice(directory)
    voice = Voice(bank, read_lexicon(directory/"pronunciation.dict"))
    known = voice.lexicon.keys() | bank["observed_pronunciations"].keys()
    voice.expression = InventoryExpression(bank,directory)
    used = 0
    for row in rows:
        if all(w in known for w in WORD.findall(chunks(row["text"]))):
            voice.plan(row["text"])
            used += 1
    return used, voice.expression.observations


def train(corpus, directory, jobs):
    rows = json.loads((corpus/"clips.json").read_bytes())
    if not rows or any(row["role"]!="inventory" or row["track"] in RESERVED for row in rows):
        raise ValueError("Expected inventory chapters only")
    data = defaultdict(list)
    count = 0
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for used, batch in pool.map(observe, [(directory,rows[i::jobs]) for i in range(jobs)]):
            count += used
            for path, values in batch.items():
                data[path].extend(values)
    print(count, "texts", len(data), "regions", sum(map(len,data.values())), "observations")
    return {path:[len(values), np.median(values,axis=0).tolist()] for path,values in data.items()}


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--jobs",type=int,default=2)
    args = parser.parse_args()
    result = train(args.corpus,args.bank,args.jobs)
    with args.output.open("x") as stream:
        json.dump(result,stream,sort_keys=True)
