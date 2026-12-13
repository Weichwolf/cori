#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Learn word-length residuals from the text planner and inventory alignments."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
import json
from pathlib import Path
from collections import defaultdict
from statistics import median

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, WORD, chunks
from inference.frontend.lexical_features import GROUPS

WEAK = frozenset.union(*(frozenset(g) for g in GROUPS))


def isolated(words, index):
    return (words[index] not in WEAK and (not index or words[index-1] in WEAK)
            and (index+1 == len(words) or words[index+1] in WEAK))


def group(words, index, count):
    return f"{min(count, 3)}{int(index+1 == len(words))}{int(isolated(words, index))}"


def fit(rows, shorten=False):
    """Fit the source duration error by syllable count and phrase context."""
    from experiments.archive.phone_envelope import RESERVED

    groups = defaultdict(list)
    for track, words, i, labels, _, _, reference, source in rows:
        if track in RESERVED:
            raise ValueError("Reserved chapter in timing data")
        count = sum(p[0] in VOWELS for p in labels)
        if count and words[i] not in WEAK:
            groups[group(words, i, count)].append(reference-source)
    return {key: max(-30 if shorten else 0, min(60, round(median(values))))
            for key, values in sorted(groups.items()) if len(values) >= 100}


def focus_lengths(phones, durations, ranges, stress, milliseconds):
    """Adjust source time on a content word’s primary vowel before MIDI sustain."""
    learned = isinstance(milliseconds, dict)
    if not learned and not 0 <= milliseconds <= 80:
        raise ValueError("Expected a focus allowance between zero and 80 ms")
    words = [word for _, _, word in ranges]
    result = list(durations)
    for index, (start, end, word) in enumerate(ranges):
        if word in WEAK or (not learned and not isolated(words, index)):
            continue
        vowels = [i for i in range(start, end+1) if phones[i][0] in VOWELS]
        primary = stress.get((word, len(vowels)))
        if learned:
            value = milliseconds.get(group(words, index, len(vowels)), 0)
            if not -30 <= value <= 60:
                raise ValueError("Invalid learned duration allowance")
            if len(vowels) == 1:
                primary = 0
        else:
            value = milliseconds
        if primary is not None:
            k = vowels[primary]
            result[k] += max(1-result[k], -result[k]//3, round(value*.001*RATE))
    return result


def collect(batch):
    from training.corpus.alignment_io import read_tier
    from experiments.archive.word_clock import intervals
    from experiments.archive.speech import Voice, read_voice
    from inference.frontend.lexicon import read_lexicon

    corpus, source, rows = batch
    bank = read_voice(source)
    if bank["phrase_model"].get("focus_ms"):
        raise ValueError("Expected a baseline plan")
    voice = Voice(bank, read_lexicon(source/"pronunciation.dict"))
    known = voice.lexicon.keys() | bank["observed_pronunciations"].keys()
    result = []

    def record(words, i, labels, mark, lengths):
        planned.append((words, i, labels, mark, lengths))

    for row in rows:
        if any(w not in known for w in WORD.findall(chunks(row["text"]))):
            continue
        planned = []
        plan = voice.plan(row["text"], observe_target=record)
        source_ms = []
        for (a, b, target), item in zip(intervals(plan["events"]), planned, strict=True):
            if target != sum(item[-1]):
                raise ValueError("Source and target word orders disagree")
            source_ms.append(round(1000*(b-a)/RATE))
        aligned = [(w, round(1000*(b-a))) for a, b, w in
                   read_tier(corpus/"textgrids"/(row["id"]+".TextGrid"), "words") if WORD.fullmatch(w)]
        matches = SequenceMatcher(None, [ws[i] for ws, i, *_ in planned],
                                  [w for w, ms in aligned], autojunk=False)
        for i, j, size in matches.get_matching_blocks():
            for k in range(size):
                ms = aligned[j+k][1]
                if 30 <= ms <= 1300:
                    result.append((row["track"], *planned[i+k], ms, source_ms[i+k]))
    return result


def gather(corpus, source, jobs):
    from experiments.archive.phone_envelope import RESERVED

    rows = json.loads((corpus/"clips.json").read_bytes())
    if not rows or any(r["role"] != "inventory" or r["track"] in RESERVED for r in rows):
        raise ValueError("Expected inventory chapters only")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        batches = [(corpus, source, rows[i::jobs]) for i in range(jobs)]
        for batch in pool.map(collect, batches):
            yield from batch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    rows = list(gather(args.corpus, args.bank, args.jobs))
    print(len(rows), "inventory words", fit(rows, True))
    with args.output.open("x") as stream:
        json.dump(rows, stream, ensure_ascii=False, separators=(",", ":"))
