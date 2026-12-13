#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Separate vowel and consonant timing errors in words with one held vowel."""

import argparse
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, WORD
from experiments.archive.measure_phone_duration import aligned
from experiments.archive.measure_stress import aligned_spans
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, read_voice
from inference.frontend.lexicon import phrase_parts


def held_keys(directory,folder,variant):
    bank = read_voice(directory)
    keys = set()
    for path in sorted((folder/"grids").glob("*--"+variant+".TextGrid")):
        case = path.stem.split("--")[0]
        midi = folder/"midi"/(path.stem+".mid")
        score = performance(midi if midi.exists() else folder/(case+".mid"),bank,PRELUDE)
        centres = [(e["at"]+e["gate"]/2)/RATE for e in score["events"] if "gate" in e]
        for i,(word,phones) in enumerate(aligned_spans(path)):
            if len(phones)==1:
                _,a,b = phones[0]
                if any(a<=t<b for t in centres):
                    keys.add((case,i,word))
    return keys


def clause_ends(directory,folder,variant):
    model = read_voice(directory)["phrase_model"]
    ends = set()
    for path in sorted((folder/"synth/cori").glob("*--"+variant+".lab")):
        case = path.stem.split("--")[0]
        index = 0
        for part in phrase_parts(path.read_text(),model.get("linked_commas",()),model.get("trailing_commas",())):
            words = WORD.findall(part)
            if words:
                index += len(words)
                ends.add((case,index-1,words[-1]))
    return ends


def components(phones):
    vowel = [i for i,(p,_) in enumerate(phones) if p and p[0] in VOWELS]
    if len(vowel)!=1:
        raise ValueError("Expected one vowel")
    i = vowel[0]
    return np.array([sum(t for _,t in phones[:i]),phones[i][1],
                     sum(t for _,t in phones[i+1:]),sum(t for _,t in phones)])


def compare(keys,runs):
    rows = []
    for key in sorted(keys):
        ref = runs[0][key][0]
        labels = [p for p,_ in ref]
        if not all(labels) or sum(p[0] in VOWELS for p in labels)!=1:
            continue
        if any(run[key][0]!=ref for run in runs):
            raise ValueError("Reference phoneme intervals differ")
        if any([p for p,_ in run[key][1]]!=labels for run in runs):
            continue
        rows.append([components(run[key][1])-components(ref) for run in runs])
    if not rows:
        raise ValueError("No matching held single vowels")
    return np.stack(rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank",type=Path)
    parser.add_argument("variant")
    parser.add_argument("runs",nargs="+",type=Path)
    parser.add_argument("--position",choices=("all","final","interior"),default="all")
    args = parser.parse_args()
    keys = held_keys(args.bank,args.runs[0],args.variant)
    if args.position!="all":
        ends = clause_ends(args.bank,args.runs[0],args.variant)
        keys = keys & ends if args.position=="final" else keys - ends
    results = compare(keys,[aligned(folder) for folder in args.runs])
    print(len(results),"of",len(keys),"baseline held words with matching phones")
    print("Mean signed and absolute ms for onset, vowel, coda and word")
    for run,errors in zip(args.runs,results.transpose(1,0,2),strict=True):
        print(run.name,errors.mean(axis=0).round(2),abs(errors).mean(axis=0).round(2))
