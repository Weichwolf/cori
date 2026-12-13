#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Trace flagged transients through MIDI and the stored samples to inventory audio."""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate, resample_poly

from experiments.archive.bank import RATE
from training.corpus.alignment_io import load_pcm
from experiments.archive.intonation import PHASE_ONE, mix_bent, wheel_phase
from experiments.archive.measure_returns import markers
from experiments.archive.midi_speech import performance
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import PRELUDE, pcm_file, read_voice


def source_index(event, phase, t):
    position = (phase[t]-phase[event["at"]])/PHASE_ONE
    if "loop" in event:
        a,b = event["loop"]
        if position>=b:
            position = a+(position-b)%(b-a)
    return position


def similarity(pattern, source):
    """Find the best local match of the second difference, independent of gain."""
    x = np.diff(np.asarray(pattern,dtype=float),2)
    y = np.diff(np.asarray(source,dtype=float),2)
    power = np.r_[0.,np.cumsum(y*y)]
    energy = power[len(x):]-power[:-len(x)]
    score = correlate(y,x,mode="valid")/np.sqrt(np.maximum(1.,energy*(x@x)))
    best = int(score.argmax())
    return float(score[best]),best


def inventory_match(pcm,unit,position,take):
    rate = unit.get("storage_rate",RATE)
    factor = RATE//rate
    half = round(.003*rate)
    index = round(position)
    if index<half or index+half>=len(pcm):
        return None,None
    ratio = (unit["source_stop"]-unit["source_start"])/(unit["stop"]-unit["start"])
    expected = unit["source_start"]+(position*factor-unit["start"])*ratio
    start = max(0,round(expected-.020*RATE))
    source = take[start:round(expected+.020*RATE)].astype(float)
    if factor>1:
        source = resample_poly(source,1,factor)
    pattern = pcm[index-half:index+half+1]
    best = (-1.,None)
    # Consonants and vowels within one region can use different time scales.
    # Check the nominal speed and a fixed range independent of the time map.
    for scale in np.r_[ratio,1.,np.arange(.70,1.401,.005)]:
        x = np.interp(np.arange(0,len(source)-1,scale),np.arange(len(source)),source)
        if len(x)<len(pattern):
            continue
        score,lag = similarity(pattern,x)
        if score>best[0]:
            best = score,round(start+(lag+half)*factor*scale)
    return round(best[0],3),best[1]


def contrast(x,index,rate):
    """Measure the energy of a 0.5 ms burst relative to the nearby 5 ms."""
    outer,inner = round(.0025*rate),round(.00025*rate)
    if index<outer or index+outer>=len(x):
        return None
    frame = x[index-outer:index+outer+1].astype(float)
    high = frame-gaussian_filter1d(frame,rate*.00004)
    power = high**2
    centre = power[outer-inner:outer+inner+1].mean()
    surround = max(power[:outer-inner].mean(), power[outer+inner+1:].mean())
    return 10*np.log10((centre+4)/(surround+4))


def audit(corpus,directory,run):
    data = read_voice(directory)
    units = {u["file"]:u for u in data["units"]}
    cases = json.loads((run/"result/comparison.json").read_bytes())
    cache = {}

    @lru_cache(maxsize=512)
    def load(file):
        return np.asarray(pcm_file(directory,file,raw=True))

    for name,case in cases.items():
        flags = [p for p in case["isolated_impulses"]["generated"] if not p["repeats_at_voice_period"]]
        if not flags:
            continue
        midi = run/"midi"/(name+".mid")
        if not midi.exists():
            midi = run/(name.split("--")[0]+".mid")
        score = performance(midi,data,PRELUDE)
        if score.get("balance"):
            raise ValueError("Expected a dry or breath-controlled performance")
        mix = mix_bent(score,load)
        rate,audio = wavfile.read(run/"clips"/(name+".wav"))
        gain = 32767*10**(-1/20)/max(1,np.max(abs(mix)))
        if rate!=RATE or not np.array_equal(audio,np.rint(mix*gain).astype("<i2")):
            raise ValueError("MIDI replay differs from the measured WAV")
        clocks = {r:wheel_phase(score,r) for r in (RATE,RATE//2)}
        edges = list(markers(score,units))
        for flag in flags:
            t = round(flag["time_seconds"]*RATE)
            if not 0<t<len(mix)-1:
                raise ValueError("Expected an interior impulse")
            step = int(np.diff(mix[t-1:t+2],2)[0])
            parts = []
            for note in score["events"]:
                if t+1<note["at"] or t-1>=note["at"]+note["frames"]:
                    continue
                solo = mix_bent(dict(score,events=[note]),load)
                value = int(np.diff(solo[t-1:t+2],2)[0])
                parts.append((value,note))
            if not parts or abs(step-sum(v for v,_ in parts))>2*(len(parts)+1):
                raise ValueError("Could not reconstruct impulse from individual voices")
            value,note = max(parts,key=lambda pair:abs(pair[0]))
            unit = units[note["file"]]
            if unit["track"] in RESERVED:
                raise ValueError("Unexpected held-out source")
            phase = clocks[unit.get("storage_rate",RATE)]
            pos = source_index(note,phase,max(t,note["at"]))
            take = load_pcm(corpus/"decoded",unit["track"],cache)
            corr,source = inventory_match(load(note["file"]),unit,pos,take)
            distance,kind = min((abs(t-f),k) for f,k,_ in edges)
            local_distance,local_kind = min((abs(t-f),k) for f,k,_ in
                                             markers(dict(score,events=[note]),units))
            stored_db = contrast(load(note["file"]),round(pos),unit.get("storage_rate",RATE))
            source_db = contrast(take,source,RATE) if source is not None else None
            excess = None if stored_db is None or source_db is None else round(stored_db-source_db,2)
            yield dict(case=name,**flag,step=step,dominant_step=value,
                       remainder=step-value,file=note["file"],sample_frame=round(pos,2),
                       phones=" ".join(unit["phones"]),track=unit["track"],
                       source_frame=source,source_correlation=corr,
                       nearest_boundary=kind,boundary_distance_frames=distance,
                       sample_boundary=local_kind,sample_distance_frames=local_distance,
                       stored_excess_db=excess)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus","bank","run","output"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    rows = list(audit(args.corpus,args.bank,args.run))
    if rows:
        with args.output.open("x",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(len(rows),"flags",sum((r["source_correlation"] or 0)>=.8 for r in rows),
          "inventory matches at or above 0.8")
