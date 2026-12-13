#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Separate release level and filter effects using unchanged word boundaries."""

import argparse
import csv
from pathlib import Path

import numpy as np

from scipy.signal import butter, sosfilt

from experiments.archive.bank import RATE
from inference.frontend.text import phone, VOWELS
from training.corpus.alignment_io import read_tier
from experiments.archive.measure_stops import activity
from experiments.archive.stop_usage import STOPS
from experiments.evaluation.compare_book import audio, rms, slice_audio, spectral_measure
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, direct_render, read_voice


def onset(phones, start, end):
    group = [(a,b,p) for a,b,p in phones if start<=(a+b)/2<end]
    if len(group)<2 or phone(group[0][2]) not in STOPS or phone(group[1][2])[:1] not in VOWELS:
        return None
    return start,group[0][1],group[1][1]


def details(signal, interval):
    a,b,c = interval
    pcm = slice_audio(signal,a,c)*32768
    high = sosfilt(butter(4,2300,fs=RATE,btype="highpass",output="sos"),pcm)
    split = (round(b*RATE)-round(a*RATE))/RATE
    return (activity(pcm,high,0,split,len(pcm)/RATE),
            spectral_measure(slice_audio(signal,a,b))[0],
            spectral_measure(slice_audio(signal,b,c))[0])


def measure(root, source, shaped, output):
    base,trial = (root/("v1-development-"+name) for name in (source,shaped))
    bank = read_voice(root/shaped)
    output.mkdir()
    rows = {}
    with (base/"result/words.csv").open() as stream:
        for word in csv.DictReader(stream):
            if word["variant"]==source:
                rows.setdefault(word["case"],[]).append(word)
    for case,words in rows.items():
        before = performance(base/"midi"/f"{case}--{source}.mid",bank,PRELUDE)
        after = performance(trial/"midi"/f"{case}--{shaped}.mid",bank,PRELUDE)
        for field in ("events","wheel","frames"):
            if before[field]!=after[field]:
                raise ValueError(f"{case} changed {field}")
        if before["breath"]==after["breath"] and not after.get("balance"):
            continue
        reference = audio(base/"clips"/f"{case}--original.wav")
        signals = {}
        for name,score in (("base",before),("level",dict(after,balance=[])),
                           ("filter",dict(after,breath=before["breath"])),("both",after)):
            wav = output/f"{case}--{name}.wav"
            direct_render(root/shaped,score,wav,-1)
            signals[name] = audio(wav)
        for name,directory,variant in (("base",base,source),("both",trial,shaped)):
            if not np.array_equal(signals[name],audio(directory/"clips"/f"{case}--{variant}.wav")):
                raise ValueError(f"Replay mismatch in {case}")
        grids = [read_tier(base/"grids"/f"{case}--{name}.TextGrid","phones")
                 for name in ("original",source)]
        for word in words:
            a,b,c,d = (float(word[k]) for k in ("original_start","original_end","generated_start","generated_end"))
            if all(np.array_equal(slice_audio(signal,c,d),slice_audio(signals["base"],c,d))
                   for signal in signals.values()):
                continue
            original = spectral_measure(slice_audio(reference,a,b))[0]
            row = dict(case=case,index=word["index"],word=word["word"],
                       **{name:rms(original-spectral_measure(slice_audio(signal,c,d))[0])
                          for name,signal in signals.items()})
            ref = onset(grids[0],a,b)
            generated = onset(grids[1],c,d)
            if ref and generated:
                ms,stop,vowel = details(reference,ref)
                for name,signal in signals.items():
                    length,attack,body = details(signal,generated)
                    row[name+"_activity_ms"] = abs(ms-length)
                    row[name+"_stop_db"] = rms(stop-attack)
                    row[name+"_vowel_db"] = rms(vowel-body)
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("source")
    parser.add_argument("shaped")
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    rows = list(measure(args.root,args.source,args.shaped,args.output))
    if not rows:
        raise ValueError("No changed words")
    with (args.output/"words.csv").open("x",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    for name in ("base","level","filter","both"):
        delta = np.array([r[name]-r["base"] for r in rows])
        print(name,len(rows),delta.mean(),sum(delta<-.01),sum(delta>.01))
        for metric in ("activity_ms","stop_db","vowel_db"):
            key = name+"_"+metric
            values = [r[key] for r in rows if key in r]
            if values:
                print(metric,len(values),np.mean(values))
