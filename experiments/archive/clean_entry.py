#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Taper stray frication before voiced phrase starts in the shared bank."""

import argparse
from pathlib import Path
import shutil

import numpy as np

from experiments.archive.bank import RATE, write_sample
from inference.frontend.text import SILENCE, SONORANTS, VOWELS
from experiments.archive.book_cases import audit_bank
from experiments.archive.build_bank import valid_cut
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.speech import pcm_file, read_voice


def taper(unit,pcm):
    phones = unit["phones"]
    if (len(phones)<2 or phones[0]!=SILENCE or phones[1][0] not in VOWELS|SONORANTS
            or unit.get("inhale") or unit.get("loop")):
        return pcm
    rate = unit.get("storage_rate",RATE)
    width = round(.005*rate)
    centre = unit["start"]+(unit.get("anchors") or [unit["stop"]-unit["start"]])[0]
    count = min(8,int(centre*rate/RATE)//width-2,len(pcm)//width)
    if count<2:
        return pcm
    blocks = pcm[:count*width].reshape(count,width).astype(float)
    power = np.mean(blocks**2,axis=1)
    edge = np.mean(np.diff(blocks,axis=1)**2,axis=1)
    active = (edge>100) & (edge>.1*power)
    # Only remove a noisy prefix. A later burst can be part of the phone.
    stop = 0
    while stop<count and (active[stop] or power[stop]<100):
        stop += 1
    if active[:stop].sum()<2:
        return pcm
    gain = np.sin(np.pi/2*np.clip((np.arange(len(pcm))/width-stop+.5)/2,0,1))**2
    y = np.rint(pcm*gain).astype("<i2")
    # The bank stores cuts starting on a positive crossing.
    positive = np.flatnonzero(y>0)
    if not len(positive):
        return pcm
    y[:positive[0]] = 0
    return y if valid_cut(y) else pcm


def build(source,output):
    bank = read_voice(source)
    audit_bank(source,bank,EXCLUDED)
    output.mkdir()
    (output/"units").mkdir()
    for name in ('bank.json',"phrase-model.json","stress.dict","pronunciation.dict","prosody.json","english.udpipe"):
        if (source/name).exists():
            shutil.copyfile(source/name,output/name)
    for unit in bank["units"]:
        name = unit["file"]
        x = np.asarray(pcm_file(source,name,raw=True),dtype="<i2")
        y = taper(unit,x)
        if y is x:
            shutil.copyfile(source/name,output/name)
        else:
            print(name,unit["phones"])
            write_sample(output/name,y.tobytes(),unit["key"],unit.get("storage_rate",RATE))
    print(audit_bank(output,read_voice(output),EXCLUDED))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    build(args.source,args.output)
