#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Render a fixed inventory subset to measure colour after MIDI playback."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

from scipy.io import wavfile

from experiments.archive.bank import RATE
from inference.frontend.text import WORD, chunks
from training.corpus.alignment_io import load_pcm
from experiments.archive.midi_speech import performance
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import PRELUDE, Voice, compile_voice, direct_render, read_voice, to_midi
from inference.frontend.lexicon import read_lexicon


def select(clips,known,count):
    if count<1 or not clips or any(c["track"] in RESERVED or c["role"]!="inventory" for c in clips):
        raise ValueError("Expected inventory tracks and positive clip count")
    by_track = defaultdict(list)
    for clip in clips:
        if clip["track"]>=100:
            continue
        if 6<=clip["duration"]<=14 and set(WORD.findall(chunks(clip["text"])))<=known:
            by_track[clip["track"]].append(clip)
    for track in sorted(by_track):
        items = sorted(by_track[track],key=lambda c:c["id"])
        selected = min(len(items),count)
        for i in range(selected):
            yield items[(2*i+1)*len(items)//(2*selected)]


def render(corpus,source,output,count):
    bank = read_voice(source)
    lexicon = read_lexicon(source/"pronunciation.dict")
    voice = Voice(bank,lexicon)
    known = lexicon.keys() | bank["observed_pronunciations"].keys()
    rows = list(select(json.loads((corpus/"clips.json").read_bytes()),known,count))
    if not rows:
        raise ValueError("No eligible inventory text")
    output.mkdir()
    for folder in ("clips","midi","grids","synth/cori"):
        (output/folder).mkdir(parents=True)
    cache = {}
    for row in rows:
        name = row["id"]+"--inventory"
        score = compile_voice(row["text"],voice,source)
        midi = output/"midi"/(name+".mid")
        to_midi(score,midi)
        wave = output/"synth/cori"/(name+".wav")
        direct_render(source,performance(midi,bank,PRELUDE),wave,-1)
        wave.with_suffix(".lab").write_text(" ".join(WORD.findall(chunks(row["text"])))+"\n")
        shutil.copyfile(wave,output/"clips"/wave.name)
        ref = row["id"]+"--original"
        samples = load_pcm(corpus/"decoded",row["track"],cache)
        start = round(row["offset_seconds"]*RATE)
        pcm = samples[start:start+round(row["duration"]*RATE)]
        wavfile.write(output/"clips"/(ref+".wav"),RATE,pcm)
        shutil.copyfile(corpus/"textgrids"/(row["id"]+".TextGrid"),output/"grids"/(ref+".TextGrid"))
    (output/"inventory.json").write_text(json.dumps(rows,indent=2))
    print(len(rows),"calibration clips")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus","bank","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--count",type=int,default=2)
    args = parser.parse_args()
    render(args.corpus,args.bank,args.output,args.count)
