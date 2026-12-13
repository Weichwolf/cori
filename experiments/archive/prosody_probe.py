#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Diagnose the MIDI renderer with word-level guidance on inventory chapters only."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from inference.frontend.text import WORD, VOWELS, chunks, phone
from training.corpus.alignment_io import load_pcm, read_tier
from experiments.archive.build_bank import level_and_pitch
from experiments.archive.midi_speech import performance
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import PRELUDE, Voice, compile_voice, direct_render, read_voice, to_midi
from inference.frontend.lexicon import read_lexicon


def eligible(row,units):
    track = row["track"]
    if row["role"]!="inventory" or track in RESERVED or track>30:
        return False
    a = round(row["offset_seconds"]*RATE)
    b = a+round(row["duration"]*RATE)
    margin = round(.1*RATE)
    return all(u["track"]!=track or u["source_start"]>=b+margin or u["source_stop"]<=a-margin
               for u in units)


def select(corpus,bank,lexicon,count):
    seen = set()
    for row in json.loads((corpus/"clips.json").read_bytes()):
        if row["track"] in seen or row["anchor_coverage"]<.95 or not row["text"].endswith("."):
            continue
        words = WORD.findall(chunks(row["text"]))
        if not 14<=len(words)<=26 or not all(w in lexicon for w in words):
            continue
        if not eligible(row,bank["units"]):
            continue
        grid = corpus/"textgrids"/(row["id"]+".TextGrid")
        marks = [(a,b,w) for a,b,w in read_tier(grid,"words") if WORD.fullmatch(w)]
        if words!=[w for _,_,w in marks]:
            continue
        seen.add(row["track"])
        yield row,grid,marks
        if len(seen)==count:
            return
    raise ValueError(f"Only {len(seen)} eligible inventory chapters")


def readings(source,grid,marks):
    centres = [(a+b)/2 for a,b,label in read_tier(grid,"phones")
               if b-a>=.03 and (p:=phone(label)) and p[0] in VOWELS]
    for a,b,word in marks:
        pitch = [level_and_pitch(source,round(t*RATE))[1] for t in centres if a<=t<b]
        valid = [hz for hz in pitch if 125<hz<335]
        yield word,round((b-a)*RATE),float(np.median(valid)) if valid else None


class Probe(Voice):
    def plan(self,text,**kwargs):
        if self.guide is None:
            return super().plan(text,**kwargs)
        values = iter(self.guide)
        def adjust(words,mark,phones,ranges,lengths,targets):
            for i,(a,b,w) in enumerate(ranges):
                label,duration,hz = next(values)
                if label!=w or targets[i][0]!=w:
                    raise ValueError("Unexpected word in guided planning")
                if hz is not None:
                    targets[i] = w,hz
                scale = duration/sum(lengths[a:b+1])
                lengths[a:b+1] = [max(1,round(t*scale)) for t in lengths[a:b+1]]
        score = super().plan(text,observe_clause=adjust,**kwargs)
        if next(values,None) is not None:
            raise ValueError("Unconsumed word guidance")
        return score


def render(corpus,directory,output,count):
    bank = read_voice(directory)
    lexicon = read_lexicon(directory/"pronunciation.dict")
    cases = list(select(corpus,bank,lexicon,count))
    voice = Probe(bank,lexicon)
    cache = {}
    for folder in ("clips","synth/cori","midi"):
        (output/folder).mkdir(parents=True)
    for row,grid,marks in cases:
        ident = row["id"]
        text = row["text"].replace("\n"," ")
        start = round(row["offset_seconds"]*RATE)
        source = load_pcm(corpus/"decoded",row["track"],cache)[start:start+round(row["duration"]*RATE)]
        wavfile.write(output/"clips"/(ident+"--original.wav"),RATE,source)
        guide = list(readings(source,grid,marks))
        print(ident,len(guide),sum(hz is not None for _,_,hz in guide),flush=True)
        for name,voice.guide in (("text",None),("guided",guide)):
            score = compile_voice(text,voice,directory)
            mid = output/"midi"/f"{ident}--{name}.mid"
            to_midi(score,mid)
            direct_render(directory,performance(mid,bank,PRELUDE),output/"clips"/(mid.stem+".wav"),-1)
            (output/"synth/cori"/(mid.stem+".lab")).write_text(text+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus","directory","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--count",type=int,default=12)
    args = parser.parse_args()
    render(args.corpus,args.directory,args.output,args.count)
