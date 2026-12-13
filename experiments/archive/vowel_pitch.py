#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Estimate pitch movement within voiced vowels relative to the word's pitch."""

from collections import defaultdict
from difflib import SequenceMatcher
import json
import math

from experiments.archive.bank import RATE
from inference.frontend.text import SILENCE, VOWELS, WORD, phone

FRACTIONS = (.15,.5,.85)


def keys(index, count, rank, total, label, duration):
    edge = "e" if index+1==count else "b" if index==0 else "p" if index+2==count else "m"
    part = "s" if total==1 else "f" if rank==0 else "l" if rank+1==total else "i"
    length = "L" if duration>=.135 else "M" if duration>=.075 else "S"
    return (edge+part,edge+part+length,edge+part+length+label)


def observations(batch):
    from bisect import bisect_left
    from statistics import median
    from experiments.archive.build_bank import level_and_pitch
    from training.corpus.alignment_io import load_pcm, read_tier
    from inference.frontend.lexicon import phrase_parts

    corpus,clips = batch
    cache = {}
    result = []
    for clip in clips:
        signal = load_pcm(corpus/"decoded",clip["track"],cache)
        grid = corpus/"textgrids"/(clip["id"]+".TextGrid")
        words = [(a,b,w) for a,b,w in read_tier(grid,"words") if WORD.fullmatch(w)]
        vowels = [(a,b,p) for a,b,label in read_tier(grid,"phones")
                  if (p:=phone(label)) and p[0] in VOWELS]
        centres = [(a+b)/2 for a,b,_ in vowels]
        expected = []
        for clause in phrase_parts(clip["text"]):
            tokens = WORD.findall(clause)
            expected.extend((w,i,len(tokens)) for i,w in enumerate(tokens))
        matches = SequenceMatcher(None,[w for _,_,w in words],[w for w,_,_ in expected],autojunk=False)
        for i,j,size in matches.get_matching_blocks():
            for offset in range(size):
                begin,end,_ = words[i+offset]
                _,index,count = expected[j+offset]
                group = vowels[bisect_left(centres,begin):bisect_left(centres,end)]
                contours = []
                for rank,(a,b,p) in enumerate(group):
                    if b-a<.04:
                        continue
                    pitch = []
                    for t in FRACTIONS:
                        sample = round(RATE*(clip["offset_seconds"]+a+t*(b-a)))
                        level,hz = level_and_pitch(signal,sample)
                        if 115<hz<365 and level>-52:
                            pitch.append(1200*math.log2(hz))
                    if len(pitch)==3 and max(pitch)-min(pitch)<570:
                        contours.append((keys(index,count,rank,len(group),p,b-a),pitch))
                if contours:
                    centre = median(pitch[1] for _,pitch in contours)
                    result.extend((features,[v-centre for v in pitch]) for features,pitch in contours)
    return result


def train(corpus,jobs):
    from concurrent.futures import ProcessPoolExecutor
    from statistics import median
    from experiments.archive.phone_envelope import RESERVED

    clips = json.loads((corpus/"clips.json").read_bytes())
    tracks = sorted({row["track"] for row in clips})
    if not tracks or set(tracks)&RESERVED or any(row["role"]!="inventory" for row in clips):
        raise ValueError("Expected training-only clips")
    groups = defaultdict(list)
    batches = [(corpus,clips[i::jobs]) for i in range(jobs)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for batch in pool.map(observations,batches):
            for features,pitch in batch:
                for key in features:
                    groups[key].append(pitch)
    profiles = {k:[round(median(col)) for col in zip(*rows)] for k,rows in groups.items()
                if len(rows)>=120}
    if not profiles:
        raise ValueError("Insufficient voiced observations")
    print(sum(len(rows) for k,rows in groups.items() if len(k)==2),"voiced vowels",len(profiles),"profiles")
    return {"vowel_shapes":profiles,"vowel_tracks":tracks}


def extend_glide(shape, seconds, gain, onset_ms=85):
    """Extend a sustained vowel's predicted slope about its centre pitch."""
    weight = max(0., min(1., (seconds*1000-onset_ms)/55))
    half = (shape[2]-shape[0])/2
    offset = weight*max(-95., min(95., gain*half))
    # Pull the endpoints equally toward a straight line through the centre.
    correction = weight*(shape[1]-(shape[0]+shape[2])/2)
    return [shape[0]+correction-offset, shape[1], shape[2]+correction+offset]


def shape_events(sequence, phones, durations, words, profiles, energy=None, accent=None, stress=None, context_levels=None, context_pitch=None, long_slope=0., slope_onset_ms=85, direction=None, direction_blend=1.):
    """Map word-relative vowel movement across adjacent notes and held nuclei."""
    import numpy as np

    starts = [0.]*len(phones)
    origins = []
    cursor = index = 0
    for unit,fallback in sequence:
        origins.append(cursor-unit["start"])
        marks = [0,*unit.get("anchors",[]),unit["stop"]-unit["start"]]
        if len(marks)!=len(unit["phones"]):
            return sequence
        if fallback:
            if unit["phones"][0]==SILENCE:
                index += 1
                starts[index] = cursor
        elif not unit.get("nucleus"):
            for j,(a,b) in enumerate(zip(marks,marks[1:])):
                fraction = (unit["fractions"][j] if "fractions" in unit else
                            durations[index]/sum(durations[index:index+2]))
                index += 1
                starts[index] = cursor+a+fraction*(b-a)
        cursor += marks[-1]
    if index!=len(phones)-1:
        return sequence
    knots = [(0.,0)]
    targets = []
    contrasts = []
    intervals = []
    for i,(a,b,word) in enumerate(words):
        vowels = [k for k in range(a,b+1) if phones[k][0] in VOWELS]
        shapes,levels = [],[]
        for rank,k in enumerate(vowels):
            width = starts[k+1]-starts[k]
            terms = keys(i,len(words),rank,len(vowels),phones[k],width/RATE)
            shapes.append(next((profiles[key] for key in reversed(terms) if key in profiles),None))
            levels.append(energy.get(terms[1]) if energy else None)
        if accent and stress and all(shapes) and all(levels):
            from experiments.archive.accent import adjust
            primary = stress.get((word,len(vowels)))
            if primary is not None and accent.get("feedback"):
                desired,db = adjust(accent["profiles"],primary,i,len(words),shapes,levels,1.,1.)
                centres = [((starts[k]+starts[k+1])/2,shape[1],level[1]/10)
                           for k,shape,level in zip(vowels,desired,db,strict=True)
                           if starts[k+1]-starts[k]>=.035*RATE]
                if len(centres)>=2:
                    contrasts.append(centres)
            shapes,levels = adjust(accent["profiles"],primary,
                                   i,len(words),shapes,levels,accent["pitch"],accent["level"])
        if context_pitch:
            from experiments.archive.context_pitch import contour, terms_for
            primary = stress.get((word,len(vowels))) if stress else None
            for rank,k in enumerate(vowels):
                terms = terms_for(word,i,len(words),rank,len(vowels),primary,
                                  phones[k-1],phones[k],phones[k+1],(starts[k+1]-starts[k])/RATE)
                shapes[rank] = contour(context_pitch,terms,shapes[rank])
        if context_levels:
            from experiments.archive.context_energy import features, predict
            primary = stress.get((word,len(vowels))) if stress else None
            for rank,k in enumerate(vowels):
                terms = features(word,i,len(words),rank,len(vowels),primary,
                                 phones[k-1],phones[k],phones[k+1],(starts[k+1]-starts[k])/RATE)
                levels[rank] = predict(context_levels,terms)
        for k,shape,level in zip(vowels,shapes,levels,strict=True):
            first,last = starts[k:k+2]
            width = last-first
            if level and width>=.04*RATE:
                targets.extend((first+t*width,db/10) for t,db in zip(FRACTIONS,level,strict=True))
            if not shape or width<.04*RATE:
                continue
            if direction and k in direction:
                from experiments.archive.vowel_direction import adjust as adjust_direction
                shape = adjust_direction(shape,direction[k],direction_blend)
                if width>=.055*RATE:
                    intervals.append((first+.23*width,first+.77*width,float(direction[k][0])))
            if long_slope:
                shape = extend_glide(shape, width/RATE, long_slope, slope_onset_ms)
            # Return to the word target between distant voiced regions.
            if first-knots[-1][0]>.09*RATE:
                knots.extend([(knots[-1][0]+.04*RATE,0),(first-.04*RATE,0)])
            knots.extend((first+t*width,c) for t,c in zip(FRACTIONS,shape,strict=True))
    if len(knots)==1 and not targets:
        return sequence
    knots.append((cursor,0))
    times,cents = np.asarray(knots).T
    output = []
    for origin,(unit,fallback) in zip(origins,sequence,strict=True):
        first,last = origin+unit["start"],origin+unit["stop"]
        inside = times[(times>first)&(times<last)]
        span = np.r_[first,inside,last]
        curve = np.interp(span,times,cents)
        shaped = dict(unit,pitch_shape=[(span-origin).tolist(),curve.tolist()])
        if targets:
            points = [(t-origin,db) for t,db in targets if first<=t<last]
            if points:
                shaped["energy_targets"] = points
        for a,b,step in intervals:
            if first<=a<last:
                shaped.setdefault("direction_targets",[]).append((a-origin,b-origin,step))
        for group in contrasts:
            if first<=group[0][0]<last:
                shaped.setdefault("accent_targets",[]).append(
                    [(t-origin,pitch,db) for t,pitch,db in group])
        output.append((shaped,fallback))
    return output


if __name__=="__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--jobs",type=int,default=4)
    args = parser.parse_args()
    if args.jobs < 1 or args.output.exists():
        parser.error("Expected positive jobs and a new output path")
    args.output.write_text(json.dumps(train(args.corpus,args.jobs),ensure_ascii=False,separators=(",",":")))
