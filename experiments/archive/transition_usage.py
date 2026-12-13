#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Rank missing recordings by joins made by the text compiler on inventory text."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from inference.frontend.text import WORD, SILENCE, chunks
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import Voice, read_voice
from inference.frontend.lexicon import read_lexicon


def missing_spans(files, units, inventory):
    """Combine up to three adjacent one-shots across matching phone centres."""
    for i,path in enumerate(files):
        first = units[path]
        if first.get("nucleus") or first.get("inhale"):
            continue
        labels = tuple(first["phones"])
        for following in files[i+1:i+3]:
            unit = units[following]
            if (unit.get("nucleus") or unit.get("inhale") or labels[-1]==SILENCE
                    or labels[-1]!=unit["phones"][0]):
                break
            labels += tuple(unit["phones"][1:])
            if labels not in inventory:
                yield labels


def fallback_pairs(events):
    """Count one missing transition for each matched pair of half phones."""
    for left,right in zip(events,events[1:]):
        if (left["fallback"] and right["fallback"] and
                left["phones"][-1]==right["phones"][0]==SILENCE):
            yield left["phones"][0],right["phones"][-1]


def replacement_order(units, counts):
    """Keep one recording per diphone and all dedicated playback regions."""
    diphones = defaultdict(list)
    replaceable = []

    def hits(index):
        return counts.get(units[index]["file"], 0)

    for index, unit in enumerate(units):
        if any(unit.get(key) for key in ("nucleus", "inhale", "loop", "lexemes", "aspirated", "held_take")):
            continue
        phones = tuple(unit["phones"])
        if len(phones) == 2:
            diphones[phones].append(index)
        elif len(phones) > 2:
            replaceable.append(index)
    for group in diphones.values():
        replaceable.extend(sorted(group, key=hits)[:-1])
    return sorted(replaceable, key=lambda i: (hits(i), -units[i]["storage_bytes"], i))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    rows = json.loads((args.corpus/"clips.json").read_bytes())
    if any(r["role"]!="inventory" or r["track"] in RESERVED for r in rows):
        parser.error("Expected only inventory chapters")
    bank = read_voice(args.bank)
    voice = Voice(bank,read_lexicon(args.bank/"pronunciation.dict"))
    units = {u["file"]:u for u in bank["units"]}
    known = voice.lexicon.keys() | bank["observed_pronunciations"].keys()
    counts,pairs,fallbacks = Counter(),Counter(),Counter()
    used = 0
    for row in rows:
        if any(word not in known for word in WORD.findall(chunks(row["text"]))):
            continue
        events = voice.plan(row["text"])["events"]
        fallbacks.update(fallback_pairs(events))
        files = [e["file"] for e in events]
        counts.update(files)
        pairs.update(missing_spans(files,units,voice.inventory))
        used += 1
    if not used:
        parser.error("No inventory clips matched the pronunciation dictionary")
    report = dict(used=used,skipped=len(rows)-used,counts=counts,pairs=pairs.most_common(12000),
                  fallback_pairs=fallbacks.most_common())
    report["replacement_order"] = [bank["units"][i]["file"]
                                   for i in replacement_order(bank["units"], counts)]
    args.output.write_text(json.dumps(report,ensure_ascii=False))


if __name__=="__main__":
    main()
