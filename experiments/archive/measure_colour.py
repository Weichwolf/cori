#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare matched phone spectra across the speech and upper noise bands."""

import argparse
from collections import defaultdict
from difflib import SequenceMatcher
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.text import SILENCE, phone
from training.corpus.alignment_io import read_tier
from experiments.evaluation.compare_book import audio
from experiments.archive.phone_envelope import family

N = 1024
EDGES = np.array([90,300,500,750,1000,1500,2000,3000,4000,5500,7500,10000,13000,16500,20000])
FREQ = np.fft.rfftfreq(N,1/RATE)
BANDS = ((FREQ>=EDGES[:-1,None]) & (FREQ<EDGES[1:,None])).astype(float)
WINDOW = np.hanning(N+1)[:-1]


def profiles(folder,stem):
    signal = audio(folder/"clips"/(stem+".wav"))
    intervals = [(a,b,phone(p)) for a,b,p in read_tier(folder/"grids"/(stem+".TextGrid"),"phones")
                 if phone(p) not in (None,SILENCE)]
    centres = [round((a+b)*RATE/2) for a,b,_ in intervals]
    if not centres:
        return []
    indices = np.asarray(centres)[:,None]+np.arange(N)-N//2
    frames = signal[indices.clip(0,len(signal)-1)]
    power = abs(np.fft.rfft(frames*WINDOW)/WINDOW.sum())**2 @ BANDS.T
    level = 10*np.log10(np.maximum(1e-12,power.sum(axis=1)))
    reference = np.percentile(level,80)
    result = []
    for i,(a,b,p) in enumerate(intervals):
        value = None
        if b-a>=.035 and level[i]>reference-32 and 0<=indices[i,0] and indices[i,-1]<len(signal):
            bands = 10*np.log10(np.maximum(power[i],10**((reference-85)/10)))
            value = np.r_[level[i]-reference,bands-level[i]]
        result.append((p,value))
    return result


def pairs(folder,variant):
    data = {}
    for path in sorted((folder/"clips").glob(f"*--{variant}.wav")):
        case = path.stem.split("--")[0]
        original = profiles(folder,case+"--original")
        replay = profiles(folder,path.stem)
        match = SequenceMatcher(None,[p for p,_ in original],[p for p,_ in replay],autojunk=False)
        for i,j,n in match.get_matching_blocks():
            for k in range(n):
                p,a = original[i+k]
                _,b = replay[j+k]
                if a is not None and b is not None:
                    data[case,i+k,p] = a,b
    if not data:
        raise ValueError("No matching phone centres")
    return data


def report(studies,consonants=False):
    shared = sorted(set.intersection(*(set(rows) for rows in studies)))
    if not shared:
        raise ValueError("No shared observations")
    result = []
    for study in studies:
        groups = defaultdict(list)
        for key in shared:
            a,b = study[key]
            if not np.array_equal(a,studies[0][key][0]):
                raise ValueError("Reference profiles differ")
            label = key[2]
            group = family(label)
            if consonants:
                if label[0] in "szʃʒ":
                    group = "sibilant"
                elif label in ("p","t","k","b","ɡ","d"):
                    group = "stop"
            groups[group].append(b-a)
        result.append({k:dict(count=len(g),bias=np.median(g,axis=0).round(2).tolist(),
                              upper_abs_db=round(float(np.mean(abs(np.array(g)[:,8:11]))),3),
                              mean_abs_db=round(float(np.mean(abs(np.array(g)[:,1:11]))),3))
                       for k,g in groups.items()})
    return result


def fixed_midi(folder,variant,bank_path):
    """Hold MIDI and both alignments fixed while changing the sample bank."""
    from experiments.archive.midi_speech import performance
    from experiments.archive.speech import PRELUDE, direct_render, read_voice

    bank = read_voice(bank_path)
    with TemporaryDirectory(prefix="cori-colour-") as tmp:
        root = Path(tmp)
        (root/"clips").mkdir()
        (root/"grids").symlink_to((folder/"grids").resolve())
        for wav in sorted((folder/"clips").glob(f"*--{variant}.wav")):
            case = wav.stem.split("--")[0]
            ref = folder/"clips"/(case+"--original.wav")
            (root/"clips"/ref.name).symlink_to(ref.resolve())
            path = folder/"midi"/(wav.stem+".mid")
            if not path.is_file():
                path = folder/(case+".mid")
            direct_render(bank_path,performance(path,bank,PRELUDE),root/"clips"/wav.name,-1)
        return pairs(root,variant)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry",nargs=2,action="append",required=True)
    parser.add_argument("--replay",type=Path,action="append",default=[])
    parser.add_argument("--consonants",action="store_true",help="Separate sibilants and stops")
    args = parser.parse_args()
    if args.replay and len(args.entry)!=1:
        parser.error("Fixed MIDI replay requires a single baseline")
    studies = [pairs(Path(d),n) for d,n in args.entry]
    names = [str(Path(d)/n) for d,n in args.entry]
    for source in args.replay:
        folder,variant = args.entry[0]
        studies.append(fixed_midi(Path(folder),variant,source))
        names.append(str(source))
    for label,result in zip(names,report(studies,args.consonants),strict=True):
        print(label,json.dumps(result))
