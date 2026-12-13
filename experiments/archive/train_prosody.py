#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit word durations and vowel pitch contours from the training chapters."""

import argparse
from bisect import bisect_left
from collections import defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path
from statistics import median

from experiments.archive.bank import RATE
from inference.frontend.text import SILENCE, VOWELS, WORD, phone
from experiments.archive.build_bank import level_and_pitch
from training.corpus.alignment_io import load_pcm, read_tier
from inference.frontend.lexicon import PUNCTUATION, phrase_parts
from experiments.archive.speech import word_position

MAX_WORDS = 1050
MAX_PHONE_PROFILES = 480
MAX_COMMA_WORDS = 10


def phrase_words(text):
    mark = ""
    for part in phrase_parts(text):
        if PUNCTUATION.fullmatch(part):
            mark = part[-1]
            continue
        words = WORD.findall(part)
        for index, word in enumerate(words):
            yield word, word_position(index,len(words)), mark if index==0 else ""


def word_observation(samples, phones, centres, first, last):
    start = bisect_left(centres,first)
    stop = bisect_left(centres,last)
    values = []
    labels = []
    durations = []
    for at in range(start,stop):
        begin,end,label = phones[at]
        if not label or label == SILENCE:
            continue
        length = round((end-begin)*1000/RATE)
        labels.append(label)
        durations.append(length)
        if length >= 30 and label[0] in VOWELS:
            _,pitch = level_and_pitch(samples,centres[at])
            if pitch:
                values.append(pitch)
    contour = (median(values),values[0],values[-1]) if values else (0,0,0)
    return contour,tuple(labels),durations


def reduce(observations, minimum):
    if len(observations) < minimum:
        return None
    duration = round(median(row[0] for row in observations))
    voiced = [row for row in observations if row[1]]
    if len(voiced) >= (minimum+1)//2:
        middle, first, last = (round(median(row[i] for row in voiced),1) for i in (1,2,3))
    else:
        middle = first = last = 0
    return [duration,middle,len(observations),first,last]


def train(corpus, grids, *, long_pauses=False):
    manifest = json.loads((corpus/"clips.json").read_text())
    training = {entry["id"]:entry for entry in manifest if entry["role"]=="inventory"}
    word_position_data = defaultdict(lambda: defaultdict(list))
    word_phones = defaultdict(lambda: defaultdict(list))
    by_position = defaultdict(list)
    pauses = defaultdict(list)
    comma_pauses = defaultdict(list)
    cache = {}
    phrase_pitches = []
    tracks = set()
    word_count = 0
    for path in sorted(grids.rglob("*.TextGrid")):
        item = training.get(path.stem)
        if item is None:
            continue
        tracks.add(item["track"])
        audio = load_pcm(corpus/"decoded",item["track"],cache)
        origin = round(item["offset_seconds"]*RATE)
        words = [(origin+round(start*RATE),origin+round(end*RATE),label)
                 for start,end,label in read_tier(path,"words") if WORD.fullmatch(label)]
        phones = [(origin+round(start*RATE),origin+round(end*RATE),phone(label))
                  for start,end,label in read_tier(path,"phones")]
        centres = [(start+end)//2 for start,end,_ in phones]
        book = list(phrase_words(item["text"]))
        clause_lengths = []
        length = 0
        for _, _, mark in book:
            clause_lengths.append(min(length, MAX_COMMA_WORDS))
            length = 1 if mark else length+1
        paired = SequenceMatcher(None,[row[2] for row in words],[row[0] for row in book],autojunk=False)
        for i,j,count in paired.get_matching_blocks():
            for offset in range(count):
                start,stop,word = words[i+offset]
                _,position,mark = book[j+offset]
                if offset and mark:
                    pause = round((start-words[i+offset-1][1])*1000/RATE)
                    if pause>=0 and (pause<=850 or (long_pauses and mark!=",")):
                        pauses[mark].append(pause)
                        if mark == ",":
                            comma_pauses[clause_lengths[j+offset]].append(pause)
                length = round((stop-start)/RATE*1000)
                if not 20 <= length <= 950:
                    continue
                contour,labels,durations = word_observation(audio,phones,centres,start,stop)
                record = length,*contour
                word_position_data[word][position].append(record)
                word_position_data[word]["any"].append(record)
                by_position[position].append(record)
                if contour[0]:
                    phrase_pitches.append(contour[0])
                if labels:
                    word_phones[word][labels].append(durations)
                word_count += 1
    if not word_count or not phrase_pitches:
        raise ValueError("No training words were matched to the recordings")
    entries = {}
    phone_profiles = {}
    for word in sorted(word_position_data,key=lambda label: -len(word_position_data[label]["any"]))[:MAX_WORDS]:
        row = {position:value for position, observations in word_position_data[word].items()
               if (value:=reduce(observations,4 if position=="any" else 12))}
        if row:
            entries[word] = row
        if word in word_phones and len(phone_profiles)<MAX_PHONE_PROFILES:
            labels,observations = max(word_phones[word].items(),key=lambda item: len(item[1]))
            if len(observations)>=8:
                durations = [round(median(values)) for values in zip(*observations,strict=True)]
                phone_profiles[word] = [labels,durations]
    return {"speaker":"Cori Samuel", "rate":RATE, "training_tracks":sorted(tracks),
            "word_observations":word_count, "mean_pitch":round(median(phrase_pitches),1),
            "by_position":{key:reduce(values,6) for key,values in by_position.items()},
            "words":entries,"word_phones":phone_profiles,
            "comma_ms":[round(median(comma_pauses[n])) if len(comma_pauses[n]) >= 30 else None
                        for n in range(1, MAX_COMMA_WORDS+1)],
            "pauses_ms":{key:round(median(values)) for key,values in pauses.items()
                         if len(values)>=30}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("grids",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--long-pauses",action="store_true",
                        help="Include pauses over 850 ms in sentence punctuation medians")
    options=parser.parse_args()
    data=train(options.corpus,options.grids,long_pauses=options.long_pauses)
    options.output.parent.mkdir(parents=True,exist_ok=True)
    options.output.write_text(json.dumps(data,ensure_ascii=False,separators=(",",":"))+"\n")
    print(f"{data['word_observations']:,} aligned words, {len(data['words'])} word entries, "
          f"median voiced pitch {data['mean_pitch']:.1f} Hz")


if __name__ == "__main__":
    main()
