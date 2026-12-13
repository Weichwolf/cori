#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Prepare one-shot spectra for the bends predicted from inventory texts."""

import json
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.text import WORD, chunks
from experiments.archive.expressive_midi import HOP, WHEEL_CENTER
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import Voice, read_voice
from inference.frontend.lexicon import read_lexicon


def observations(batch):
    directory,rows = batch
    bank = read_voice(directory)
    voice = Voice(bank,read_lexicon(directory/"pronunciation.dict"))
    known = voice.lexicon.keys() | bank["observed_pronunciations"].keys()
    stats = {}
    used = 0
    for row in rows:
        if any(w not in known for w in WORD.findall(chunks(row["text"]))):
            continue
        score = voice.plan(row["text"])
        times,bends,_,_ = voice.expression.initial_wheel(score)
        cents = bends*(100.*bank["bend_range"]/WHEEL_CENTER)
        used += 1
        for event in score["events"]:
            if event.get("inhale") or "loop" in event:
                continue
            path = event["file"]
            if path not in stats:
                grid = np.arange(0,event["frames"],HOP)
                stats[path] = [grid,np.zeros(len(grid)),0]
            grid,total,_ = stats[path]
            total += np.interp(event["at"]+grid,times,cents)
            stats[path][2] += 1
    return used,stats


def train(corpus,directory,jobs):
    from concurrent.futures import ProcessPoolExecutor

    rows = json.loads((corpus/"clips.json").read_bytes())
    if not rows or any(r["role"]!="inventory" or r["track"] in RESERVED for r in rows):
        raise ValueError("Expected inventory texts only")
    totals = {}
    clips = 0
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for used,stats in pool.map(observations,[(directory,rows[i::jobs]) for i in range(jobs)]):
            clips += used
            for path,(_,values,count) in stats.items():
                if path not in totals:
                    totals[path] = [np.zeros_like(values),0]
                totals[path][0] += values
                totals[path][1] += count
    if not totals:
        raise ValueError("No usable one-shots")
    print(clips,"texts",len(totals),"regions",sum(n for _,n in totals.values()),"notes")
    return {path:values/(count+3) for path,(values,count) in totals.items()}


def prepare(pcm,rate,bends,depth):
    """Shift the smoothed envelope opposite to playback, keeping harmonic phases."""
    from scipy.ndimage import gaussian_filter1d,map_coordinates
    from scipy.signal import stft,istft
    from experiments.archive.build_bank import valid_cut

    if not depth or not np.any(bends):
        return pcm.copy()
    size = 1024*rate//RATE
    hop = size//8
    signal = np.pad(pcm.astype(float)/32768,(0,max(0,size-len(pcm))))
    frequencies,times,z = stft(signal,fs=rate,nperseg=size,noverlap=size-hop)
    power = abs(z)**2
    # Smooth power before taking logs to suppress individual harmonics.
    envelope = 10*np.log10(1e-10+gaussian_filter1d(power,3.2,axis=0))
    pattern = gaussian_filter1d(bends.astype(float),2.5)
    cents = np.interp(times*RATE,np.arange(len(pattern))*HOP,pattern)
    bins,frames = np.indices(power.shape)
    shifted = map_coordinates(envelope,[bins*2**(cents/1200),frames],order=1,mode="nearest")
    strength = np.clip((frequencies-240)/400,0,1)*np.clip((9200-frequencies)/1600,0,1)
    db = gaussian_filter1d(shifted-envelope,1.8,axis=1).clip(-8,8)*strength[:,None]
    gain = 10**(db*depth/20)
    norm = np.sqrt((power.sum(axis=0)+1e-10)/((power*gain**2).sum(axis=0)+1e-10))
    _,output = istft(z*gain*norm,fs=rate,nperseg=size,noverlap=size-hop)
    first,last = np.flatnonzero(pcm)[[0,-1]]
    index = np.arange(len(pcm))
    fade = np.clip(np.minimum(index-first,last-index)/(.003*rate)-.08,0,1)
    result = pcm+(output[:len(pcm)]*32768-pcm)*fade
    result = np.rint(result*min(1.,32760/abs(result).max())).astype("<i2")
    if not valid_cut(result):
        raise ValueError("Invalid zero crossing after envelope correction")
    return result


def build(source,dest,profiles,depth):
    import shutil
    from experiments.archive.bank import write_sample
    from experiments.archive.book_cases import audit_bank
    from experiments.archive.speech import pcm_file

    bank = read_voice(source)
    before = audit_bank(source,bank,RESERVED)
    dest.mkdir(parents=True,exist_ok=False)
    (dest/"units").mkdir()
    for name in ('bank.json',"phrase-model.json","prosody.json","prosody-midi.npz","pronunciation.dict"):
        if (source/name).is_file():
            shutil.copyfile(source/name,dest/name)
    changed = 0
    for unit in bank["units"]:
        path = unit["file"]
        if "loop" in unit or path not in profiles or unit.get("inhale"):
            shutil.copyfile(source/path,dest/path)
            continue
        rate = unit.get("storage_rate",RATE)
        pcm = np.asarray(pcm_file(source,path,raw=True,expected_rate=rate))
        result = prepare(pcm,rate,profiles[path],depth)
        write_sample(dest/path,result.tobytes(),unit["key"],rate)
        changed += int(not np.array_equal(result,pcm))
    after = audit_bank(dest,read_voice(dest),RESERVED)
    if before!=after:
        raise ValueError("Bank layout changed")
    print(dest,changed,"modified regions",after["max_playback_bytes"],"bytes",flush=True)


if __name__=="__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--depth",type=float,default=.65)
    args = parser.parse_args()
    if args.jobs<1 or not 0<=args.depth<=1 or args.output.exists():
        parser.error("Use positive jobs, depth in [0,1] and a new destination")
    build(args.bank,args.output,train(args.corpus,args.bank,args.jobs),args.depth)
