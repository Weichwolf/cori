#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare MIDI dynamics at fixed vowel boundaries across gain variants."""

import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, phone
from experiments.archive.breath import levels
from training.corpus.alignment_io import read_tier
from experiments.archive.midi_speech import read_tracks
from experiments.archive.vowel_pitch import FRACTIONS


def anchors(grid):
    result = []
    for a,b,label in read_tier(grid,"phones"):
        p = phone(label)
        if p and p[0] in VOWELS:
            points = [round((a+t*(b-a))*RATE) for t in FRACTIONS]
            result.append((p,points if b-a>=.040 else None))
    return result


def matched(reference,generated):
    match = SequenceMatcher(None,[p for p,_ in reference],[p for p,_ in generated],autojunk=False)
    for i,j,size in match.get_matching_blocks():
        for k in range(size):
            a,b = reference[i+k][1],generated[j+k][1]
            if a and b:
                yield a,b


def read_levels(path,points):
    rate,samples = wavfile.read(path)
    if rate!=RATE or samples.ndim!=1 or samples.dtype!=np.int16:
        raise ValueError("Expected mono PCM16 at 44.1 kHz")
    values = levels(samples,np.asarray(points).ravel()).reshape(-1,3)
    return values-np.median(values[:,1]),len(samples)


def performance(path):
    division,events = read_tracks(path,allow_pitch_wheel=True)
    other = [e for e in events if not (e[1]&240==176 and e[2]==2)]
    return (division,other),len(events)-len(other)


def compare(folder,baseline,variants):
    return compare_runs(folder,baseline,{v:(folder,v) for v in variants})


def compare_runs(folder,baseline,runs):
    """Use the first render's alignments for all gain-only comparisons."""
    result = {name:[] for name in runs}
    counts = {name:0 for name in runs}
    eligible = 0
    for wave in sorted((folder/"clips").glob("*--"+baseline+".wav")):
        case = wave.stem.split("--")[0]
        path = folder/"midi"/(wave.stem+".mid")
        if not path.exists():
            path = folder/(case+".mid")
        base = folder/"grids"
        ref = anchors(base/(case+"--original.TextGrid"))
        syn = anchors(base/(wave.stem+".TextGrid"))
        eligible += sum(points is not None for _,points in ref)
        pairs = list(matched(ref,syn))
        if not pairs:
            raise ValueError(f"No vowel matches for {case}")
        a,b = zip(*pairs)
        reference,_ = read_levels(folder/"clips"/(case+"--original.wav"),a)
        notes,_ = performance(path)
        length = wavfile.read(wave,mmap=True)[1].shape[0]
        for name,(root,variant) in runs.items():
            stem = case+"--"+variant
            if root!=folder:
                original = Path("clips")/(case+"--original.wav")
                if (folder/original).read_bytes()!=(root/original).read_bytes():
                    raise ValueError(f"Reference mismatch in {stem}")
            midi = root/"midi"/(stem+".mid")
            events,controls = performance(midi if midi.exists() else root/(case+".mid"))
            values,size = read_levels(root/"clips"/(stem+".wav"),b)
            if notes!=events or size!=length:
                raise ValueError(f"Timing or non-breath performance changed in {stem}")
            result[name].append(values-reference)
            counts[name] += controls
    if not eligible:
        raise ValueError("Missing baseline passages")
    report = {}
    for name,parts in result.items():
        delta = np.vstack(parts)
        report[name] = dict(cc2=counts[name],matched=len(delta),eligible=eligible,
                            median_abs_db=float(np.median(abs(delta))),
                            mean_abs_db=float(np.mean(abs(delta))),
                            centre_abs_db=float(np.median(abs(delta[:,1]))),
                            slope_abs_db=float(np.median(abs(delta[:,2]-delta[:,0]))))
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("baseline")
    parser.add_argument("variants",nargs="*")
    parser.add_argument("--compare",action="append",nargs=2,metavar=("FOLDER","VARIANT"))
    args = parser.parse_args()
    runs = {v:(args.folder,v) for v in [args.baseline,*args.variants]}
    for directory,variant in args.compare or ():
        runs[f"{Path(directory).name}/{variant}"] = Path(directory),variant
    if len(runs)<2:
        parser.error("Expected at least one comparison variant")
    print(json.dumps(compare_runs(args.folder,args.baseline,runs),indent=2))
