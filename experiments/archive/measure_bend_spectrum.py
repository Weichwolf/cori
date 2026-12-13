#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare vowel centres at performed and neutral playback speed."""

from difflib import SequenceMatcher
from functools import lru_cache

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, phone
from training.corpus.alignment_io import read_tier
from experiments.archive.intonation import PHASE_ONE, mix_bent, wheel_phase
from experiments.archive.midi_speech import performance
from experiments.archive.phone_envelope import SIZE, WINDOW, spectrum, family
from experiments.archive.speech import PRELUDE, pcm_file, read_voice


def neutral(score,phase):
    """Remove bend, mapping note and controller times onto integrated source time."""
    def at(t):
        return round(phase[t]/PHASE_ONE)
    notes = []
    for original in score["events"]:
        start = original["at"]
        note = dict(original,at=at(start))
        note["frames"] = at(start+original["frames"])-note["at"]
        if "gate" in original:
            note["gate"] = at(start+original["gate"])-note["at"]
            note["frames"] = note["gate"]+original["frames"]-original["gate"]
        notes.append(note)
    return dict(score,wheel=[],events=notes,frames=at(len(phase)-1)+1,
                breath=[(at(t),v) for t,v in score.get("breath",[])],
                balance=[(at(t),v) for t,v in score.get("balance",[])],
                filter_changes=[(at(t),cc,v) for t,cc,v in score.get("filter_changes",[])])


def phone_centres(path, *, all_phones=False):
    return [(p,round((a+b)*RATE/2),b-a) for a,b,label in read_tier(path,"phones")
            if (p:=phone(label)) and (family(p)!="#" if all_phones else p[0] in VOWELS)]


def vowels(path):
    return phone_centres(path)


def shape(pcm,indices):
    offsets = np.arange(SIZE)-SIZE//2
    frames = pcm[np.array(indices)[:,None]+offsets]/32768
    spec = spectrum((np.fft.rfft(frames*WINDOW)/(SIZE/2)).T).T
    return spec-spec.mean(axis=1,keepdims=True)


def aligned(directory,folder,variant,*,phone_family="V"):
    bank = read_voice(directory)

    @lru_cache(maxsize=512)
    def load(path):
        return pcm_file(directory,path,raw=True)

    grids = next((folder/sub/"grids" for sub in ("audit","clean") if (folder/sub/"grids").is_dir()),
                 folder/"grids")
    labels = sorted((folder/"synth/cori").glob("*--"+variant+".lab"))
    if not labels:
        raise ValueError("Missing text cases for requested variant")
    for label_path in labels:
        case = label_path.name.split("--")[0]
        midi = folder/"midi"/(label_path.stem+".mid")
        if not midi.exists():
            midi = folder/(case+".mid")
        score = performance(midi,bank,PRELUDE)
        phase = wheel_phase(score)
        flat = mix_bent(neutral(score,phase),load)
        played = mix_bent(score,load)
        rate,ref = wavfile.read(folder/"clips"/(case+"--original.wav"))
        if rate!=RATE or ref.ndim!=1:
            raise ValueError("Expected mono reference at bank rate")
        left = phone_centres(grids/(case+"--original.TextGrid"),all_phones=phone_family!="V")
        right = phone_centres(grids/(label_path.stem+".TextGrid"),all_phones=phone_family!="V")
        matcher = SequenceMatcher(None,[v[0] for v in left],[v[0] for v in right],autojunk=False)
        rows = []
        for i,j,n in matcher.get_matching_blocks():
            for k in range(n):
                label,a,da = left[i+k]
                _,b,db = right[j+k]
                if family(label)!=phone_family:
                    continue
                if min(da,db)<.060 or min(a,len(ref)-a,b,len(played)-b)<=SIZE//2:
                    continue
                c = round(phase[b]/PHASE_ONE)
                if min(c,len(flat)-c)<=SIZE//2:
                    continue
                rate = (phase[b+SIZE//2]-phase[b-SIZE//2])/(SIZE*PHASE_ONE)
                rows.append((a,b,c,1200*np.log2(rate),label))
        if rows:
            a,b,c,bend,labels = zip(*rows)
            yield case,labels,bend,ref,a,flat,c,played,b


def measure(directory,folder,variant):
    for _,labels,bend,ref,a,flat,c,played,b in aligned(directory,folder,variant):
        profiles = np.stack((shape(ref,a),shape(flat,c),shape(played,b)),axis=1)
        yield from zip(labels,bend,profiles)


def report(rows):
    _,bends,profiles = zip(*rows)
    bend = np.asarray(bends)
    result = {}
    for name,mask in (("all",np.isfinite(bend)),("down",bend<=-100),
                      ("centre",abs(bend)<50),("up",bend>=100)):
        if not mask.any():
            continue
        values = np.array(profiles)[mask]
        errors = values[:,1:]-values[:,:1]
        smooth = gaussian_filter1d(errors,1.25,axis=2)
        result[name] = dict(vowels=int(mask.sum()),
                            distance_db=np.median(errors.std(axis=2),axis=0).round(3).tolist(),
                            envelope_db=np.median(smooth.std(axis=2),axis=0).round(3).tolist())
    return result


if __name__=="__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank",type=Path)
    parser.add_argument("run",type=Path)
    parser.add_argument("variant")
    args = parser.parse_args()
    print(json.dumps(report(list(measure(args.bank,args.run,args.variant))),indent=2))
