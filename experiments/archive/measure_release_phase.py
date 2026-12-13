#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure residual energy directly at the MIDI releases of shared held vowels."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

from experiments.archive.bank import RATE
from experiments.archive.cycle_residual import residual
from experiments.archive.midi_speech import performance
from experiments.archive.pitch_feedback import contour
from experiments.archive.speech import PRELUDE, read_voice
from experiments.archive.vowel_loop import LEAD


def measures(directory,run,name):
    bank = read_voice(directory)
    output = {}
    for path in sorted((run/"clips").glob("*--"+name+".wav")):
        case = path.name.split("--")[0]
        midi = run/"midi"/(path.stem+".mid")
        score = performance(midi if midi.exists() else run/(case+".mid"),bank,PRELUDE)
        events = score["events"]
        gates = [(i,e["at"]+e["gate"]) for i,e in enumerate(events[:-1]) if "loop" in e]
        if not gates:
            continue
        rate,pcm = wavfile.read(path)
        if rate!=RATE or pcm.ndim!=1:
            raise ValueError("Expected mono PCM at the bank rate")
        bands = np.stack([sosfiltfilt(butter(4,f,btype="bandpass",fs=RATE,output="sos"),pcm)
                          for f in [(90,1000),(1000,3000),(3000,7500)]])
        centres = np.array([t+LEAD for _,t in gates])
        pitch = contour(pcm,centres)[0]
        for (i,gate),t,cents in zip(gates,centres,pitch,strict=True):
            key = case,i,events[i]["file"],events[i+1]["file"]
            if min(t,len(pcm)-t)<.014*RATE:
                continue
            r = np.full(3,np.nan)
            if np.isfinite(cents):
                r,_ = residual(bands,t,RATE/(214*2**(cents/1200)))
            output[key] = [gate,events[i+1]["at"],*r]
    return output


def report(entries):
    runs = [measures(Path(d),Path(r),n) for d,r,n in entries]
    keys = sorted(set.intersection(*(set(r) for r in runs)))
    if not keys:
        raise ValueError("No shared held releases")
    data = np.array([[run[k] for k in keys] for run in runs])
    valid = np.isfinite(data[:,:,2])
    shared = valid.all(axis=0)
    if not shared.any():
        raise ValueError("No jointly voiced releases")
    print(len(keys),"shared gates,",shared.sum(),"voiced in every run")
    for (_,_,name),values,mask in zip(entries,data,valid,strict=True):
        delta = values[:,:2]-data[0,:,:2]
        print(name,"changed gates and attacks",np.count_nonzero(delta,axis=0),
              "voiced",mask.sum(),"median residual dB",np.median(values[shared,2:],axis=0).round(2))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--entry",nargs=3,action="append",metavar=("BANK","RUN","NAME"),required=True)
    report(cli.parse_args().entry)
