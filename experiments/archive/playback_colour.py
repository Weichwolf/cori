#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Correct repeatable phone colour errors in stored PCM using inventory replays."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.signal import stft, istft

from experiments.archive.bank import RATE, write_sample
from experiments.archive.book_cases import audit_bank
from experiments.archive.build_bank import valid_cut
from experiments.archive.measure_colour import EDGES, pairs
from experiments.archive.phone_envelope import RESERVED, family, anchors_for
from experiments.archive.speech import read_voice, pcm_file


def learn(folder):
    clips = json.loads((folder/"inventory.json").read_bytes())
    if not clips or any(c["role"]!="inventory" or c["track"] in RESERVED or c["track"]>=100
                        for c in clips):
        raise ValueError("Expected Frankenstein inventory only")
    cases = {c["id"] for c in clips}
    files = {p.stem.split("--")[0] for p in (folder/"clips").glob("*--inventory.wav")}
    if len(cases)!=len(clips) or any(c["id"].split("-")[0] != f"{c['track']:02}" for c in clips):
        raise ValueError("Inconsistent calibration track identifiers")
    if files != cases:
        raise ValueError("Calibration renders do not match the inventory")
    groups = defaultdict(list)
    for (_,_,label),(ref,syn) in pairs(folder,"inventory").items():
        groups[label].append(ref-syn)
        groups[family(label)].append(ref-syn)
    return {key:(len(rows),np.median(rows,axis=0)) for key,rows in groups.items()}


def envelope(label,profiles,individual):
    group = family(label)
    if group not in profiles:
        return np.zeros(len(EDGES))
    _,target = profiles[group]
    if individual and label in profiles:
        count,local = profiles[label]
        target = target+(local-target)*count/(count+35)
    # Keep the upper bands diagnostic only. The two storage rates have
    # different Nyquist limits and the inventory contains coded audio.
    gains = np.zeros(len(EDGES))
    gains[0] = .5*np.clip(target[0],-3,3)
    gains[1:11] = gaussian_filter1d(target[1:11],.55,mode="nearest").clip(-5,5)
    return gains


def adjust(pcm,unit,profiles,depth,individual):
    if unit.get("loop") or unit.get("inhale"):
        return pcm
    rate = unit.get("storage_rate",RATE)
    size = 1024*rate//RATE
    overlap = size-size//8
    x = np.pad(pcm.astype(float),(0,max(0,size-len(pcm))))
    hz,t,z = stft(x,fs=rate,nperseg=size,noverlap=overlap)
    values = np.stack([envelope(p,profiles,individual) for p in unit["phones"]])
    if not values.any():
        return pcm
    anchors = np.asarray(anchors_for(unit))/RATE
    curves = interp1d(anchors,values,axis=0,bounds_error=False,
                      fill_value=(values[0],values[-1]))(t)*depth
    centres = np.sqrt(EDGES[:-1]*EDGES[1:])
    db = interp1d(centres,curves[:,1:],axis=1,bounds_error=False,fill_value=0)(hz).T
    eq = 10**(db/20)
    power = abs(z)**2
    gain = np.sqrt((1+power.sum(axis=0))/(1+(power*eq**2).sum(axis=0)))
    _,output = istft(z*eq*gain*10**(curves[:,0]/20),fs=rate,nperseg=size,noverlap=overlap)
    first,last = np.flatnonzero(pcm)[[0,-1]]
    indices = np.arange(len(pcm))
    distance = np.minimum(indices-first,last-indices)
    fade = np.sin(.5*np.pi*np.clip((distance-8)/(.004*rate),0,1))**2
    y = pcm+fade*(output[:len(pcm)]-pcm)
    result = np.rint(y*min(1,32760/np.max(abs(y)))).astype("<i2")
    if not valid_cut(result):
        raise ValueError(f"Invalid endpoint in {unit['file']}")
    return result


def build(folder,source,output,depth,individual,fricatives=False):
    if not 0<depth<=1:
        raise ValueError("Expected depth in (0,1]")
    profiles = learn(folder)
    if fricatives:
        profiles = {k:v for k,v in profiles.items() if k=="F" or family(k)=="F"}
    transform_bank(source,output,lambda pcm,u:adjust(pcm,u,profiles,depth,individual))


def transform_bank(source,output,transform):
    bank = read_voice(source)
    before = audit_bank(source,bank,RESERVED)
    output.mkdir()
    (output/"units").mkdir()
    for name in ('bank.json',"phrase-model.json","prosody.json","pronunciation.dict","stress.dict"):
        shutil.copyfile(source/name,output/name)
    changed = 0
    for unit in bank["units"]:
        rate = unit.get("storage_rate",RATE)
        pcm = np.asarray(pcm_file(source,unit["file"],raw=True,expected_rate=rate))
        result = transform(pcm,unit)
        if np.array_equal(result,pcm):
            shutil.copyfile(source/unit["file"],output/unit["file"])
        else:
            write_sample(output/unit["file"],result.tobytes(),unit["key"],rate)
            changed += 1
    after = audit_bank(output,read_voice(output),RESERVED)
    if before != after:
        raise ValueError("Playback allocation changed")
    print(changed,"changed samples",after["max_playback_bytes"],"bytes")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("calibration","source","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--depth",type=float,default=1.)
    parser.add_argument("--individual",action="store_true")
    parser.add_argument("--fricatives",action="store_true")
    args = parser.parse_args()
    build(args.calibration,args.source,args.output,args.depth,args.individual,args.fricatives)
