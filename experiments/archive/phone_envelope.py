#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Learn phone spectra from inventory chapters and smooth the stored PCM offline."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.signal import istft, stft

from experiments.archive.bank import RATE, write_sample
from inference.frontend.text import SILENCE, SONORANTS, VOWELS, phone
from experiments.archive.book_cases import audit_bank
from training.corpus.alignment_io import load_pcm, read_tier
from experiments.archive.build_bank import valid_cut
from training.corpus.corpus_split import EXCLUDED as RESERVED
from experiments.archive.speech import pcm_file, read_voice

SIZE = 1024
HOP = 128
WINDOW = np.hanning(SIZE+1)[:-1]


def mel(hz):
    return 2595*np.log10(1+hz/700)


BINS = mel(np.fft.rfftfreq(SIZE,1/RATE))
KNOTS = np.linspace(mel(90),mel(8500),30)
FILTERS = np.array([np.maximum(0,np.minimum((BINS-a)/(b-a),(c-BINS)/(c-b)))
                    for a,b,c in zip(KNOTS,KNOTS[1:],KNOTS[2:])])


def family(label):
    if not label or label == SILENCE:
        return "#"
    if label[0] in VOWELS:
        return "V"
    if label[0] in SONORANTS:
        return "N"
    return "F" if label[0] in "szʃʒθðfhv" else "C"


def contexts(labels, index):
    key = labels[index]
    left = family(labels[index-1]) if index else "*"
    right = family(labels[index+1]) if index+1 < len(labels) else "*"
    return key, key+"_"+left+"*", key+"_*"+right, key+"_"+left+right


def spectrum(frames):
    return 10*np.log10(FILTERS@(abs(frames)**2)+1e-9)


def learn(corpus):
    cache = {}
    observations = defaultdict(list)
    offsets = np.arange(SIZE)-SIZE//2
    for clip in json.loads((corpus/"clips.json").read_text()):
        if clip["role"] != "inventory" or clip["track"] in RESERVED:
            raise ValueError("Expected an inventory-only corpus without reserved chapters")
        # Use the Frankenstein recording for a consistent microphone response.
        if clip["track"] > 30:
            continue
        samples = load_pcm(corpus/"decoded",clip["track"],cache)
        phones = read_tier(corpus/"textgrids"/(clip["id"]+".TextGrid"),"phones")
        labels = [phone(label) for _,_,label in phones]
        indices = [i for i,(a,b,_) in enumerate(phones)
                   if labels[i] not in (None,SILENCE) and b-a >= .020]
        if not indices:
            continue
        centres = np.array([round((clip["offset_seconds"]+sum(phones[i][:2])/2)*RATE)
                            for i in indices])
        frames = samples[(centres[:,None]+offsets).clip(0,len(samples)-1)]/32768
        spectra = spectrum((np.fft.rfft(frames*WINDOW)/(SIZE/2)).T).T
        levels = 10*np.log10(1e-10+np.mean(frames**2,axis=1))
        for i,profile,level in zip(indices,spectra,levels,strict=True):
            if level >= -54:
                for key in set(contexts(labels,i)):
                    observations[key].append(np.r_[profile-profile.mean(),level])
    return {k:np.median(v,axis=0) for k,v in observations.items() if len(v) >= 32}


def anchors_for(unit):
    anchors = [unit["start"],*[unit["start"]+a for a in unit.get("anchors",[])],unit["stop"]]
    if len(anchors) != len(unit["phones"]) or np.any(np.diff(anchors) <= 0):
        raise ValueError(f"Invalid anchor positions for {unit['file']}")
    return anchors


def match(pcm, unit, targets, continuous=False):
    x = np.pad(pcm/32768,(0,max(0,SIZE-len(pcm))))
    _,times,z = stft(x,fs=RATE,window=WINDOW,nperseg=SIZE,noverlap=SIZE-HOP)
    grid = times*RATE
    spec = spectrum(z)
    # Positive-frequency half of a Hann-windowed spectrum.
    level = 10*np.log10(1e-10+np.sum(abs(z)**2,axis=0)*4/3)
    spec -= spec.mean(axis=0)
    seq = unit["phones"]
    anchors = anchors_for(unit)
    envelope = []
    correction = np.zeros((len(spec)+1,len(anchors)))
    for i,label in enumerate(seq):
        if label not in targets:
            envelope.append(np.r_[spec[:,np.argmin(abs(grid-anchors[i]))],-50,0.])
            continue
        # Move the measurement clear of the two stored crossfades.
        pos = anchors[i]
        if i == 0:
            pos += min(.014*RATE,.36*(anchors[1]-pos))
        elif i+1 == len(seq):
            pos -= min(.014*RATE,.36*(pos-anchors[-2]))
        frame = np.argmin(abs(grid-pos))
        target = next(targets[k] for k in reversed(contexts(seq,i)) if k in targets)
        strength = {"V":1,"C":.34,"N":.85,"F":.65}.get(family(label),0)
        envelope.append(np.r_[target,strength])
        if level[frame] < -50:
            continue
        delta = target[:-1]-spec[:,frame]
        correction[:-1,i] = gaussian_filter1d(delta,.8).clip(-9,9)*strength
        correction[-1,i] = np.clip(target[-1]-level[frame],-5,5)*strength
    shaped = interp1d(anchors,correction,axis=1,bounds_error=False,
                      fill_value=(correction[:,0],correction[:,-1]))(grid)
    adjust = interp1d(KNOTS[1:-1],shaped[:-1],axis=0,bounds_error=False,fill_value=0)(BINS)
    if continuous:
        # Interpolate the target profiles and smooth the residual in time
        # and frequency. Fade correction down in quiet closures.
        ideal = interp1d(anchors,np.asarray(envelope).T,axis=1,bounds_error=False,
                         fill_value=(envelope[0],envelope[-1]))(grid)
        weight = ideal[-1]*np.clip((level+56)/18,0,1)
        contrast = gaussian_filter1d(ideal[:-2]-spec,.68,axis=0)
        residual = gaussian_filter1d(contrast,1.7,axis=1).clip(-10,10)*weight
        loudness = gaussian_filter1d(ideal[-2]-level,2.5).clip(-5,5)*weight
        target_eq = interp1d(KNOTS[1:-1],residual,axis=0,bounds_error=False,fill_value=0)(BINS)
        eq = 10**(.9*(.35*adjust+.65*target_eq)/20)
        level_change = .72*(.4*shaped[-1]+.6*loudness)
    else:
        eq = 10**(.8*adjust/20)
        level_change = .56*shaped[-1]
    # Preserve frame energy before applying the separately learned level change.
    power = abs(z)**2
    gain = np.sqrt((1e-10+power.sum(axis=0))/(1e-10+(power*eq**2).sum(axis=0)))
    gain *= 10**(level_change/20)
    _,out = istft(z*eq*gain,fs=RATE,window=WINDOW,nperseg=SIZE,noverlap=SIZE-HOP)
    active = np.flatnonzero(pcm)
    indices = np.arange(len(pcm))
    fade = np.clip(np.minimum(indices-active[0],active[-1]-indices)/140-.06,0,1)
    y = pcm+(out[:len(pcm)]*32768-pcm)*fade
    y = np.rint(y*min(1,32760/abs(y).max())).astype("<i2")
    return y if valid_cut(y) else pcm.astype("<i2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--continuous",action="store_true",
                        help="Match interpolated phone profiles throughout each region")
    args = parser.parse_args()
    bank = read_voice(args.bank)
    before = audit_bank(args.bank,bank,RESERVED)
    targets = learn(args.corpus)
    if not targets:
        parser.error("No phone profiles found")
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"units").mkdir()
    for name in ('bank.json',"phrase-model.json","prosody.json","prosody-midi.npz","pronunciation.dict"):
        if (args.bank/name).is_file():
            shutil.copyfile(args.bank/name,args.output/name)
    for unit in bank["units"]:
        source = np.asarray(pcm_file(args.bank,unit["file"]),float)
        pcm = match(source,unit,targets,args.continuous)
        write_sample(args.output/unit["file"],pcm.tobytes(),unit["key"])
    storage = audit_bank(args.output,read_voice(args.output),RESERVED)
    if storage != before:
        raise ValueError("The envelope correction changed storage requirements")
    print(json.dumps(storage))


if __name__ == "__main__":
    main()
