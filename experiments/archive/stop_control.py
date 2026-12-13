#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit short parallel BP12 and breath gestures for word-initial releases."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from experiments.archive.bank import CHANNEL, RATE
from experiments.archive.breath import NEUTRAL
from training.corpus.alignment_io import load_pcm
from experiments.archive.speech import pcm_file
from experiments.archive.speech_filter import coefficients
from experiments.archive.stop_bank import collect

WINDOW = round(.040*RATE)
MARGIN = round(.005*RATE)
HALF = round(.008*RATE)
BINS = np.searchsorted(np.fft.rfftfreq(WINDOW,1/RATE),[500,2300,4000,7200])


def profile(segment, vowel):
    """Band power before the vowel relative to its centre."""
    power = np.abs(np.fft.rfft(segment)/WINDOW)**2
    bands = np.add.reduceat(power,BINS,axis=-1)[...,:3]
    return 10*np.log10((2*bands+1)/(np.mean(vowel.astype(float)**2)+1))


def fit(corpus, source, settings):
    units = [u for u in json.loads((source/'bank.json').read_bytes())["units"] if u.get("aspirated")]
    _,_,pool = collect(corpus,units,{u["file"]:1 for u in units},True)
    cache = {}
    targets = defaultdict(list)
    ends = {}
    for labels,rows in pool.items():
        for track,a,b,centres,_,coverage in rows:
            ends[track,centres[-1],labels] = b
            if coverage<.9 or centres[0]-b<HALF:
                continue
            x = load_pcm(corpus/"decoded",track,cache)
            v = centres[0]
            targets[labels[0]].append(profile(x[b-MARGIN-WINDOW:b-MARGIN],x[v-HALF:v+HALF]))
    result = {}
    for u in units:
        labels = tuple(u["phones"])
        target = np.median(targets[labels[0]],axis=0)
        end = ends[u["track"],u["source_stop"],labels]-u["source_start"]+u["start"]-MARGIN
        if end<WINDOW or end>=u["stop"]:
            continue
        x = np.asarray(pcm_file(source,u["file"]),float)
        v = u["start"]+u["anchors"][0] if u.get("anchors") else u["stop"]
        v += u["source_start"]-u["start"]
        vowel = load_pcm(corpus/"decoded",u["track"],cache)[v-HALF:v+HALF]
        dry = x[end-WINDOW:end]
        wet = lfilter(*coefficients(*settings),x[:end])[-WINDOW:]
        balances = np.arange(0,97,8)
        levels = np.arange(-3.,4.1,.5)
        mixed = dry+(wet-dry)*balances[:,None]/128
        predicted = profile(mixed,vowel)
        delta = predicted[:,None,:]+levels[None,:,None]-target
        cost = np.mean(delta**2,axis=2)+.3*levels**2+2*(balances[:,None]/96)**2
        i,j = np.unravel_index(cost.argmin(),cost.shape)
        if cost[0,np.argmin(abs(levels))]-cost[i,j] > 1:
            result[u["file"]] = [int(end),int(balances[i]),float(levels[j])]
    return result


def shape(score, controls, frame):
    """Overlay release gestures while preserving ongoing CC2 motion."""
    spans = []
    for event in score["events"]:
        if event["file"] in controls:
            end,wet,db = controls[event["file"]]
            a,b = (frame(event["at"]+offset) for offset in (end-WINDOW,end))
            if a<0 or b<=a or spans and a<spans[-1][1]:
                raise ValueError("Invalid or overlapping release gesture")
            spans.append((a,b,wet,db))
    if not spans:
        return
    cc = 0xb0|CHANNEL
    changes = {}
    messages = []
    for t,payload in score["messages"]:
        if payload[0]==cc and payload[1]==2:
            changes[t] = payload[2]
        else:
            messages.append((t,payload))
    boundaries = {}
    for a,b,wet,db in spans:
        boundaries[a] = wet,db
        boundaries[b] = 0,0
    base = previous = NEUTRAL
    balance = 0
    gain = 1
    for t in sorted(changes.keys()|boundaries.keys()):
        if t in boundaries:
            wet,db = boundaries[t]
            gain = 10**(db/20)
            if wet!=balance:
                messages.append((t,[cc,53,wet]))
                balance = wet
        base = changes.get(t,base)
        value = min(127,round(base*gain))
        if value!=previous or t in changes:
            messages.append((t,[cc,2,value]))
            previous = value
    score["messages"] = sorted(messages,key=lambda item:item[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("corpus","source","dest"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    settings = [100,18]
    controls = fit(args.corpus,args.source,settings)
    bank = json.loads((args.source/'bank.json').read_bytes())
    model = json.loads((args.source/"phrase-model.json").read_bytes())
    if model.get("balance_depth") or not controls:
        raise ValueError("Expected usable releases and a free filter path")
    bank["parallel_bp12"] = settings
    model["stop_controls"] = controls
    args.dest.mkdir()
    for name in ("units","pronunciation.dict","prosody.json","stress.dict"):
        (args.dest/name).symlink_to((args.source/name).resolve())
    for name,data in (("bank",bank),("phrase-model",model)):
        (args.dest/(name+".json")).write_text(json.dumps(data,ensure_ascii=False,separators=(",",":")))
    print(controls)
