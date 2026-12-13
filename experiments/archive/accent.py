#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Learn pitch and energy contrasts between vowels within a word."""

from collections import defaultdict
from difflib import SequenceMatcher
import json

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.text import WORD
from inference.frontend.lexical_stress import load
from experiments.archive.vowel_pitch import FRACTIONS


def groups(index, count, primary, other):
    side = "l" if other < primary else "r"
    edge = "e" if index == count-1 else "b" if not index else "m"
    distance = str(min(2,abs(other-primary)))
    return side, side+edge, side+edge+distance


def adjust(profiles, primary, index, count, shapes, levels, pitch_gain, level_gain):
    """Match pair contrasts while preserving the word mean at each time knot."""
    if primary is None or len(shapes)<2:
        return shapes, levels
    if not 0 <= primary < len(shapes) or len(levels)!=len(shapes):
        raise ValueError("Inconsistent stress position")
    pitch = np.array(shapes,dtype=float)
    energy = np.array(levels,dtype=float)
    corrections = np.zeros((len(shapes),2,len(FRACTIONS)))
    for j in range(len(shapes)):
        if j == primary:
            continue
        keys = groups(index,count,primary,j)
        expected = next(profiles[k] for k in reversed(keys) if k in profiles)
        corrections[j,0] = pitch[primary]-pitch[j]-expected[0]
        corrections[j,1] = energy[primary]-energy[j]-expected[1]
    corrections -= corrections.mean(axis=0)
    pitch += pitch_gain*corrections[:,0]
    energy += level_gain*corrections[:,1]
    return pitch.tolist(),energy.tolist()


def train(corpus, directory, dictionary):
    from training.corpus.alignment_io import load_pcm
    from experiments.archive.measure_stress import aligned_spans
    from experiments.archive.phone_envelope import RESERVED
    from experiments.archive.pitch_feedback import contour
    from inference.frontend.lexicon import phrase_parts

    clips = json.loads((corpus/"clips.json").read_bytes())
    if not clips or any(c["role"]!="inventory" or c["track"] in RESERVED for c in clips):
        raise ValueError("Expected inventory chapters only")
    model = json.loads((directory/"phrase-model.json").read_bytes())
    stress = load(dictionary)
    cache = {}
    tracks = set()
    samples = defaultdict(list)
    for clip in clips:
        track = clip["track"]
        if track > 30:
            continue
        tracks.add(track)
        pcm = load_pcm(corpus/"decoded", track, cache)
        aligned = list(aligned_spans(corpus/"textgrids"/(clip["id"]+".TextGrid")))
        expected = []
        for part in phrase_parts(clip["text"],model.get("linked_commas",()),model.get("trailing_commas",())):
            words = WORD.findall(part)
            expected.extend((word,i,len(words)) for i,word in enumerate(words))
        pairs = SequenceMatcher(None,[w for w,_ in aligned],[w for w,_,_ in expected],autojunk=False)
        for start,offset,n in pairs.get_matching_blocks():
            for k in range(n):
                word,vowels = aligned[start+k]
                primary = stress.get((word,len(vowels)))
                if primary is None:
                    continue
                _,index,count = expected[offset+k]
                times = [round(RATE*(clip["offset_seconds"]+a+t*(b-a)))
                         for _,a,b in vowels for t in FRACTIONS]
                pitch,level = contour(pcm,np.array(times))
                values = np.column_stack((pitch,level)).reshape(len(vowels),len(FRACTIONS),2)
                for j,(_,a,b) in enumerate(vowels):
                    if j == primary or min(b-a,vowels[primary][2]-vowels[primary][1]) < .035:
                        continue
                    delta = values[primary]-values[j]
                    if not np.isfinite(delta[1,0]) or abs(delta[1,0]) > 850:
                        continue
                    for key in groups(index,count,primary,j):
                        samples[key].append(delta)
    profiles = {}
    for key,rows in sorted(samples.items()):
        if len(rows)<60 or np.isfinite(rows).sum(axis=0).min()<40:
            continue
        pitch,level = np.nanmedian(rows,axis=0).T
        profiles[key] = [np.rint(pitch).astype(int).tolist(),np.rint(10*level).astype(int).tolist()]
        print(key,len(rows),profiles[key])
    if not {"l","r"}.issubset(profiles):
        raise ValueError("Insufficient inventory stress contrasts")
    return dict(tracks=sorted(tracks),profiles=profiles)


def contrast_groups(events):
    for event in events:
        for group in event.get("accent_targets",()):
            yield [(event["at"]+offset,pitch,db) for offset,pitch,db in group]


def feedback(groups, grid, values, column, limit):
    """Correct relative prominence only for measurable, adjacent syllables."""
    correction = np.zeros(len(grid))
    weight = np.zeros(len(grid))
    for group in groups:
        offsets = []
        errors = []
        for target in group:
            at = target[0]
            lo,hi = np.searchsorted(grid,[at-.013*RATE, at+.013*RATE])
            local = values[lo:hi]
            valid = local[np.isfinite(local)]
            if len(valid)<2 or len(valid)*2<len(local):
                continue
            offsets.append(at)
            errors.append(target[column]-np.median(valid))
        if len(errors)<2:
            continue
        # Avoid shifting the entire word when the recording is in another register.
        errors = np.clip(errors-np.mean(errors),-limit,limit)
        for at,error in zip(offsets,errors,strict=True):
            radius = .070*RATE
            lo,hi = np.searchsorted(grid,[at-radius,at+radius])
            window = .5+.5*np.cos(np.pi*(grid[lo:hi]-at)/radius)
            correction[lo:hi] += window*error
            weight[lo:hi] += window
    return correction/np.maximum(weight,1.)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("corpus","directory","dictionary","output"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    result = train(args.corpus,args.directory,args.dictionary)
    with args.output.open("x") as stream:
        json.dump(result,stream,separators=(",",":"))
