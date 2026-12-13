#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Learn which side of a short comma-delimited expression carries a break."""

import argparse
from collections import defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path

from inference.frontend.text import WORD
from training.corpus.alignment_io import read_tier


def examples(text,aligned):
    from inference.frontend.lexicon import phrase_parts

    words = []
    singletons = set()
    previous = []
    for part in phrase_parts(text):
        if part=="," and len(previous)==1:
            singletons.add(len(words)-1)
        previous = WORD.findall(part)
        words.extend(previous)
    match = SequenceMatcher(None,[w for _,_,w in aligned],words,autojunk=False)
    for i,j,count in match.get_matching_blocks():
        for offset in range(count-1):
            if j+offset in singletons:
                start,stop,word = aligned[i+offset]
                gap = round((aligned[i+offset+1][0]-stop)*1000)
                if gap>=0:
                    yield word,round((stop-start)*1000),gap


def linked_intro(timings):
    # Brief unstressed introductions form one rhythmic group with what
    # follows. Require the duration and silence conditions on the same take.
    return len(timings)>=10 and sum(length<270 and gap<100 for length,gap in timings)>len(timings)/2


def insertions(text, aligned):
    """Measure both edges only for three consecutive aligned words."""
    from inference.frontend.lexicon import phrase_parts

    words = []
    inserts = set()
    parts = phrase_parts(text)
    for i, part in enumerate(parts):
        tokens = WORD.findall(part)
        if (len(tokens)==1 and 2<=i<len(parts)-2 and parts[i-1]==parts[i+1]==","
                and WORD.search(parts[i-2]) and WORD.search(parts[i+2])):
            inserts.add(len(words))
        words.extend(tokens)
    if not inserts:
        return
    match = SequenceMatcher(None,[w for _,_,w in aligned],words,autojunk=False)
    for i,j,count in match.get_matching_blocks():
        for offset in range(1,count-1):
            if j+offset in inserts:
                previous,current,following = aligned[i+offset-1:i+offset+2]
                before = round((current[0]-previous[1])*1000)
                after = round((following[0]-current[1])*1000)
                if min(before,after)>=0:
                    yield current[2],before,after


def trailing_words(observations):
    return sorted(word for word,gaps in observations.items() if len(gaps)>=10
                  and sum(before<100 for before,_ in gaps)>len(gaps)/2)


def insertion_report(rows):
    """Measure short-gap precision with each inventory track left out in turn."""
    selected = correct = 0
    for held in sorted({track for track,_,_,_ in rows}):
        training = defaultdict(list)
        for track,word,before,after in rows:
            if track!=held:
                training[word].append((before,after))
        attached = trailing_words(training)
        for track,word,before,_ in rows:
            if track==held and word in attached:
                selected += 1
                correct += before<100
    return dict(examples=len(rows),attached=selected,short_gap=correct)


def train(corpus,report=False):
    from experiments.archive.phone_envelope import RESERVED

    rows = json.loads((corpus/"clips.json").read_bytes())
    if not rows or any(r["track"] in RESERVED or r["role"]!="inventory" for r in rows):
        raise ValueError("Expected inventory chapters only")
    observations = defaultdict(list)
    inserts = defaultdict(list)
    validation = []
    tracks = {row["track"] for row in rows}
    for row in rows:
        grid = corpus/"textgrids"/(row["id"]+".TextGrid")
        aligned = [(a,b,w) for a,b,w in read_tier(grid,"words") if WORD.fullmatch(w)]
        for word,before,after in insertions(row["text"],aligned):
            inserts[word].append((before,after))
            if report:
                validation.append((row["track"],word,before,after))
        # Keep the introduction model specific to the 1818 reading.
        if row["track"]>30:
            continue
        for word,length,gap in examples(row["text"],aligned):
            observations[word].append((length,gap))
    # Require repeated evidence before suppressing a punctuation boundary.
    words = sorted(w for w,timings in observations.items() if linked_intro(timings))
    if not words:
        raise ValueError("Insufficient comma timing evidence")
    if report:
        print(insertion_report(validation))
    return dict(linked_commas=words,comma_tracks=sorted(tracks),
                trailing_commas=trailing_words(inserts))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    model = json.loads((args.bank/"phrase-model.json").read_bytes())
    model.update(train(args.corpus,report=True))
    print(model["linked_commas"],model["trailing_commas"])
    with args.output.open("x") as stream:
        json.dump(model,stream,ensure_ascii=False,separators=(",",":"))
