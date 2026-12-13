#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Learn within-word vowel durations after the word-level residual network."""

import argparse
from bisect import bisect_left
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
import json
import math
from pathlib import Path
from statistics import median

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, WORD, chunks, phone
from training.corpus.alignment_io import read_tier
from training.corpus.corpus_split import EXCLUDED


def positions(word, labels, stress):
    vowels = [i for i, p in enumerate(labels) if p[0] in VOWELS]
    primary = stress.get((word, len(vowels)))
    if primary is not None:
        for rank, i in enumerate(vowels):
            role = "p" if rank == primary else "l" if rank < primary else "r"
            yield i, role, role+labels[i]


def adjust(words, phones, ranges, durations, stress, weights):
    result = list(durations)
    for a, b, word in ranges:
        for i, role, label in positions(word, phones[a:b+1], stress):
            change = weights.get(label, weights.get(role, 0))
            result[a+i] = max(1, round(durations[a+i]*math.exp(change/1000)))
    return result


def collect(batch):
    from experiments.archive.speech import Voice, read_voice
    from inference.frontend.lexicon import read_lexicon
    corpus, directory, rows = batch
    data = read_voice(directory)
    if data["phrase_model"].get("stress_clock"):
        raise ValueError("Expected unadjusted word predictions")
    voice = Voice(data, read_lexicon(directory/"pronunciation.dict"))
    stress = voice.phrase_net[2]
    known = voice.lexicon.keys() | data["observed_pronunciations"].keys()
    result = []

    def record(words, mark, phones, ranges, lengths, targets):
        for a, b, word in ranges:
            planned.append((word, phones[a:b+1], lengths[a:b+1]))

    for row in rows:
        if not set(WORD.findall(chunks(row["text"]))) <= known:
            continue
        planned = []
        voice.plan(row["text"], observe_clause=record)
        path = corpus/"textgrids"/(row["id"]+".TextGrid")
        words = [(a, b, w) for a, b, w in read_tier(path, "words") if WORD.fullmatch(w)]
        phones = read_tier(path, "phones")
        centres = [(a+b)/2 for a, b, _ in phones]
        match = SequenceMatcher(None, [w for w, _, _ in planned], [w for _, _, w in words],
                                autojunk=False)
        for i, j, n in match.get_matching_blocks():
            for k in range(n):
                word, labels, lengths = planned[i+k]
                a, b, _ = words[j+k]
                aligned = phones[bisect_left(centres, a):bisect_left(centres, b)]
                if list(labels) != [phone(p) for _, _, p in aligned]:
                    continue
                for m, role, label in positions(word, labels, stress):
                    onset, end, _ = aligned[m]
                    ratio = (end-onset)*RATE/lengths[m]
                    if .15 < ratio < 5:
                        result.append((row["track"], role, label, math.log(ratio)))
    return result


def fit(rows):
    groups = defaultdict(list)
    for _, role, label, value in rows:
        groups[role].append(value)
        groups[label].append(value)
    if not groups:
        raise ValueError("No matched stressed words")
    weights = {}
    for key, values in sorted(groups.items()):
        if len(values) < 40:
            continue
        shrink = len(values)/(len(values)+100)
        delta = max(-.72, min(.4, median(values)*shrink))
        weights[key] = round(1000*delta)
    return weights


def train(corpus, source, output, jobs):
    clips = json.loads((corpus/"clips.json").read_bytes())
    if not clips or any(r["track"] in EXCLUDED or r["role"] != "inventory" for r in clips):
        raise ValueError("Expected isolated inventory")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = [x for group in pool.map(collect, [(corpus, source, clips[i::jobs])
                                                 for i in range(jobs)]) for x in group]
    weights = fit([r for r in rows if r[0]%5])
    errors = [(abs(d), abs(d-weights.get(label, weights.get(role, 0))/1000))
              for t, role, label, d in rows if not t%5]
    print(len(rows), "vowels", len(errors), "validation log MAE",
          [sum(col)/len(col) for col in zip(*errors)])
    with output.open("x") as stream:
        json.dump(dict(stress_clock=fit(rows), stress_clock_tracks=sorted({r[0] for r in rows})),
                  stream, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus", "source", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--jobs", type=int, default=5)
    args = cli.parse_args()
    train(args.corpus, args.source, args.output, args.jobs)
