#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Review a vowel-initial two-phone word against inventory vowel spectra."""

import argparse
from bisect import bisect_left
import json
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, phone
from training.corpus.alignment_io import load_pcm, read_tier
from experiments.archive.phone_envelope import RESERVED, SIZE, WINDOW, learn, spectrum


def observations(corpus,word):
    cache = {}
    for clip in json.loads((corpus/"clips.json").read_bytes()):
        if clip["role"]!="inventory" or clip["track"] in RESERVED:
            raise ValueError("Expected inventory chapters only")
        if clip["track"]>30:
            continue
        grid = corpus/"textgrids"/(clip["id"]+".TextGrid")
        spans = [(a,b) for a,b,label in read_tier(grid,"words") if label==word]
        if not spans:
            continue
        pcm = load_pcm(corpus/"decoded",clip["track"],cache)
        sounds = read_tier(grid,"phones")
        centres = [(a+b)/2 for a,b,_ in sounds]
        for first,last in spans:
            i = bisect_left(centres,first)
            if bisect_left(centres,last)-i!=2:
                continue
            start,end,label = sounds[i]
            p = phone(label)
            if not p or p[0] not in VOWELS or end-start<.030:
                continue
            centre = round(RATE*(clip["offset_seconds"]+centres[i]))
            x = pcm[centre-SIZE//2:centre+SIZE//2].astype(float)/32768
            if len(x)!=SIZE:
                continue
            db = spectrum(np.fft.rfft(x*WINDOW)/(SIZE/2))
            yield db-db.mean()


def review(corpus,word):
    rows = list(observations(corpus,word))
    if len(rows)<32:
        raise ValueError("Insufficient inventory evidence for a pronunciation change")
    target = np.median(rows,axis=0)
    scores = [(float(np.std(target-v[:-1])),p) for p,v in learn(corpus).items()
              if "_" not in p and p[0] in VOWELS]
    return len(rows),sorted(scores)


def apply_vowel(bank,word,vowel):
    """Keep the recorded coda and prevent context selection undoing the review."""
    original = bank["observed_pronunciations"][word]
    if len(original)!=2 or original[0][0] not in VOWELS or original[1][0] in VOWELS:
        raise ValueError("Expected a vowel followed by one consonant")
    labels = [vowel,original[1]]
    if not any(u["phones"]==labels and not u.get("lexemes") and not u.get("nucleus")
               for u in bank["units"]):
        raise ValueError("No matching recorded transition")
    bank["observed_pronunciations"][word] = labels
    bank["context_pronunciations"][word] = dict.fromkeys(("vowel","consonant","end"),labels)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("word")
    parser.add_argument("--bank",type=Path)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if bool(args.bank)!=bool(args.output) or (args.output and args.output.exists()):
        parser.error("For a new manifest, specify both the bank and an unused output path")
    count,ranking = review(args.corpus,args.word)
    print(count,"tokens",ranking[:5])
    if args.output:
        data = json.loads((args.bank/'bank.json').read_bytes())
        apply_vowel(data,args.word,ranking[0][1])
        with args.output.open("x") as stream:
            json.dump(data,stream,ensure_ascii=False,separators=(",",":"))
