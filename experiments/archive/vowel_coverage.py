#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure the minimum number of vowel splices with a fixed pronunciation."""

from collections import Counter,defaultdict
from inference.frontend.text import SILENCE, VOWELS


def splice(left,right):
    if left is None or left["phones"][-1][0] not in VOWELS:
        return 0
    return int(left["track"]!=right["track"] or left["source_stop"]!=right["source_start"])


def minimum(phones,inventory,lexical=None):
    """Ignore timing and pitch, keeping adjacent regions from the same take intact."""
    paths = [dict() for _ in phones]
    paths[0][None] = (0,None)
    for i in range(len(phones)-1):
        if not paths[i]:
            continue
        for end in range(i+1,min(len(phones),i+18)):
            options = inventory.get(tuple(phones[i:end+1]),())
            if lexical and (i,end) in lexical:
                options = (*options,*lexical[i,end])
            if not options and end==i+1:
                pairs = ((x,y) for x in inventory.get((phones[i],SILENCE),())
                         for y in inventory.get((SILENCE,phones[end]),()))
            else:
                pairs = ((unit,unit) for unit in options)
            for first,last in pairs:
                cost = min(value+splice(before,first) for value,before in paths[i].values())
                key = last["track"],last["source_stop"]
                if key not in paths[end] or cost<paths[end][key][0]:
                    paths[end][key] = cost,last
    if not paths[-1]:
        raise ValueError("No path for this pronunciation")
    return min(value for value,_ in paths[-1].values())


def count(sequence):
    return sum(splice(left,right) for (left,_),(right,_) in zip(sequence,sequence[1:]))


def measure(source,texts,lexicon):
    from experiments.archive.expressive_midi import Expression
    from experiments.archive.speech import Voice, read_voice

    bank = read_voice(source)
    voice = Voice(bank,lexicon)
    result = Counter()

    class Observer(Expression):
        def open_vowels(self,sequence,durations,threshold,boundaries=()):
            split = super().open_vowels(sequence,durations,threshold,boundaries)
            result["opened"] += count(split)-count(sequence)
            return split

        def lengthen(self,sequence,phones,durations,words,goals=None):
            chosen = super().lengthen(sequence,phones,durations,words,goals)
            result["nuclei"] += sum(bool(u.get("nucleus")) for u,_ in chosen)
            result["selected"] += count(sequence)
            result["sustained"] += count(chosen)
            result["words"] += len(words)
            result["vowels"] += sum(label[0] in VOWELS for label in phones)
            lexical = defaultdict(list)
            for i,(first,_,_) in enumerate(words):
                for group in range(i,min(len(words),i+3)):
                    last = words[group][1]
                    key = tuple(w for _,_,w in words[i:group+1])
                    labels = tuple(phones[first:last+1])
                    for unit in voice.lexical.get(key,()):
                        if (first<last and unit["phones"][0]==labels[0]
                                and unit["phones"][-1]==labels[-1]):
                            lexical[first,last].append(unit)
            result["minimum"] += minimum(phones,voice.inventory,lexical)
            return chosen

    voice.expression = Observer(bank,source)
    for text in texts:
        voice.plan(text)
    return result


if __name__=="__main__":
    import argparse
    import json
    from pathlib import Path
    from experiments.archive.speech import prepare_lexicon

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank",type=Path)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("run",type=Path)
    parser.add_argument("--g2p")
    args = parser.parse_args()
    raw = {r["id"]:r["text"] for r in json.loads(args.manifest.read_bytes())}
    texts = [raw[f.stem.split("--")[0]] for f in sorted((args.run/"midi").glob("*.mid"))]
    if not texts:
        parser.error("Expected development MIDI files")
    lexicon = prepare_lexicon("\n".join(texts),args.bank/"pronunciation.dict",args.g2p)
    print(dict(measure(args.bank,texts,lexicon)))
