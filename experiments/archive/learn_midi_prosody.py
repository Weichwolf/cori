#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Train duration and pitch corrections from aligned inventory passages."""

import argparse
from bisect import bisect_left
from difflib import SequenceMatcher
import json
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.text import SILENCE, SONORANTS, VOWELS, WORD, phone
from experiments.archive.build_bank import level_and_pitch
from training.corpus.alignment_io import load_pcm, read_tier
from experiments.archive.midi_prosody import FEATURE_BUCKETS, phone_features
from inference.frontend.lexicon import PUNCTUATION, phrase_parts
from experiments.archive.speech import prosody_for, read_voice

VALIDATION_TRACKS = (7, 17, 27)
HIDDEN = 32


def text_words(text):
    result = []
    parts = phrase_parts(text)
    for index, part in enumerate(parts):
        if PUNCTUATION.fullmatch(part):
            continue
        words = WORD.findall(part)
        question = index+1<len(parts) and "?" in parts[index+1]
        result.extend((word,position,len(words),question) for position,word in enumerate(words))
    return result


def observations(corpus, grids, bank):
    clips = {row["id"]:row for row in json.loads((corpus/"clips.json").read_bytes())
             if row["role"]=="inventory"}
    features, targets, baselines, masks, tracks = [], [], [], [], []
    cache = {}
    for path in sorted(grids.rglob("*.TextGrid")):
        clip = clips.get(path.stem)
        if clip is None:
            continue
        track = clip["track"]
        signal = load_pcm(corpus/"decoded",track,cache)
        origin = round(clip["offset_seconds"]*RATE)
        intervals = [(origin+round(a*RATE),origin+round(b*RATE),phone(label))
                     for a,b,label in read_tier(path,"phones")]
        centres = [(a+b)//2 for a,b,_ in intervals]
        observed = []
        for a,b,label in read_tier(path,"words"):
            if WORD.fullmatch(label):
                first = bisect_left(centres,origin+round(a*RATE))
                stop = bisect_left(centres,origin+round(b*RATE))
                segment = [p for p in intervals[first:stop] if p[2] not in (None,SILENCE)]
                observed.append((label,segment))
        stated = text_words(clip["text"])
        paired = SequenceMatcher(None,[word for word,_ in observed],[item[0] for item in stated],
                                 autojunk=False)
        for a,b,run in paired.get_matching_blocks():
            for offset in range(run):
                i = a+offset
                word,segment = observed[i]
                if not segment:
                    continue
                _,position,count,question = stated[b+offset]
                labels = tuple(label for _,_,label in segment)
                previous = tuple(row[2] for row in observed[i-1][1]) if position and i else ()
                following = (tuple(row[2] for row in observed[i+1][1])
                             if position+1<count and i+1<len(observed) else ())
                durations,pitches = prosody_for(word,position,count,labels,bank,question)
                encoded = phone_features(word,position,count,labels,previous,following)
                for token, (start,stop,label), duration,pitch in zip(
                        encoded,segment,durations,pitches,strict=True):
                    if not .015*RATE<=stop-start<=.43*RATE:
                        continue
                    measured_pitch = 0
                    if stop-start>=.028*RATE and label[0] in VOWELS|SONORANTS:
                        _,measured_pitch = level_and_pitch(signal,(start+stop)//2)
                    features.append(token)
                    targets.append((stop-start,measured_pitch or pitch))
                    baselines.append((duration,pitch))
                    masks.append((1,bool(measured_pitch)))
                    tracks.append(track)
    return (
        np.asarray(features,dtype=np.int32), np.asarray(targets,dtype=np.float32),
        np.asarray(baselines,dtype=np.float32), np.asarray(masks,dtype=np.float32),
        np.asarray(tracks,dtype=np.int32),
    )


def predict(features, model):
    embeddings, weights, bias = model
    state = np.tanh(embeddings[features].mean(axis=1))
    return state @ weights+bias,state


def train(features, residuals, masks, selection, epochs):
    rng = np.random.default_rng(351)
    embeddings = rng.normal(0,.12,(FEATURE_BUCKETS,HIDDEN)).astype(np.float32)
    weights = rng.normal(0,.04,(HIDDEN,2)).astype(np.float32)
    bias = np.zeros(2,dtype=np.float32)
    indices = np.flatnonzero(selection)
    for epoch in range(epochs):
        rng.shuffle(indices)
        rate = .32/(1+epoch*.22)
        for batch in range(0,len(indices),384):
            i = indices[batch:batch+384]
            value,state = predict(features[i],(embeddings,weights,bias))
            derivative = np.clip(value-residuals[i],-.36,.36)*masks[i]/len(i)
            back = (derivative @ weights.T)*(1-state**2)
            weights -= rate*(state.T @ derivative)
            bias -= rate*derivative.sum(axis=0)
            np.add.at(embeddings,features[i],-rate*back[:,None,:]/features.shape[1])
    return embeddings,weights,bias


def validation(targets, baselines, masks, offsets):
    duration = (np.median(np.abs(baselines[:,0]*np.exp(offsets[:,0])-targets[:,0]))/RATE*1000)
    voiced = masks[:,1].astype(bool)
    estimate = baselines[voiced,1]*2**offsets[voiced,1]
    pitch = np.median(np.abs(1200*np.log2(estimate/targets[voiced,1])))
    return [round(float(duration),3),round(float(pitch),3)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("grids",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    features,targets,bases,masks,tracks = observations(args.corpus,args.grids,read_voice(args.bank))
    if not len(features):
        raise ValueError("No inventory phones were matched")
    residuals = np.column_stack((np.log(targets[:,0]/bases[:,0]),np.log2(targets[:,1]/bases[:,1])))
    valid = np.isin(tracks,VALIDATION_TRACKS)
    if not valid.any() or valid.all():
        raise ValueError("Training and validation must use different chapters")
    model = train(features,residuals,masks,~valid,7)
    estimates,_ = predict(features[valid],model)
    before = validation(targets[valid],bases[valid],masks[valid],np.zeros_like(estimates))
    after = validation(targets[valid],bases[valid],masks[valid],estimates)
    result = {"validation_tracks":VALIDATION_TRACKS,"training_tracks":sorted(set(tracks.tolist())),
              "observed_phones":len(features),"baseline_duration_ms_pitch_cents":before,
              "trained_duration_ms_pitch_cents":after}
    print(json.dumps(result),flush=True)
    args.output.with_suffix(".json").write_text(json.dumps(result,indent=2)+"\n")
    embeddings,weights,bias = train(features,residuals,masks,np.ones(len(features),dtype=bool),7)
    scale = float(np.max(np.abs(embeddings)))/127
    np.savez_compressed(args.output,features=np.rint(embeddings/scale).astype(np.int8),
                        scale=np.float32(scale),output=weights,bias=bias,
                        training_tracks=np.unique(tracks))


if __name__=="__main__":
    main()
