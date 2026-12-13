#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit register feedback on recompiled inventory MIDI using a voiced pitch loss."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from experiments.archive.book_cases import audit_bank
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.fit_pcm import criterion, grids, inventory, paired_windows
from experiments.archive.midi_speech import performance
from experiments.archive.pitch_feedback import contour
from experiments.archive.speech import PRELUDE, Voice, compile_voice, pcm_file, read_voice, to_midi
from inference.frontend.lexicon import read_lexicon
from experiments.archive.voice_search import audio_loss

LOW = np.array([0.,-.4,-50.,-40.,.55])
HIGH = np.array([1.8,1.,170.,60.,1.75])
WIDTH = np.array([.6,.35,60.,25.,.35])


def settings(p,model=None):
    result = dict(register_lift=p[:4],glide_gain=p[4])
    if len(p)==7:
        result["vowel_register"] = dict(model["vowel_register"],gain=p[5],limit=p[6])
    elif len(p)!=5:
        raise ValueError("Expected five or seven register controls")
    return result


def initialize(source,folder):
    global voice,directory,midi
    directory = source
    voice = Voice(read_voice(source),read_lexicon(source/"pronunciation.dict"))
    midi = folder/f"{os.getpid()}.mid"


def compile_trial(trial):
    text,params = trial
    voice.expression.model.update(settings(params,voice.expression.model))
    score = compile_voice(text,voice,directory)
    to_midi(score,midi)
    return performance(midi,voice.bank,PRELUDE)


def transport(anchors,old,new):
    """Carry baseline word probes along corresponding MIDI attacks."""
    if [n["file"] for n in old["events"]]!=[n["file"] for n in new["events"]]:
        raise ValueError("The pitch search requires a fixed sample sequence")
    def positions(s):
        return [e["at"] for e in s["events"]]+[s["frames"]]
    return np.rint(np.interp(anchors,positions(old),positions(new))).astype(int)


def motion_error(ref,syn):
    """Average pitch and within-word changes, charging separately for lost voicing."""
    a,b = (x.reshape(-1,12) for x in (ref,syn))
    valid = np.isfinite(a)
    shared = valid & np.isfinite(b)
    def cost(mask,error,cap):
        return np.where(mask,np.minimum(abs(error),cap),0).sum()/max(1,mask.sum())
    tone = cost(shared,a-b,600)
    missed = np.count_nonzero(valid & ~shared)/max(1,valid.sum())
    extra = np.count_nonzero(~valid & np.isfinite(b))/a.size
    slope = cost(shared[:,3:] & shared[:,:-3],(a-b)[:,3:]-(a-b)[:,:-3],300)
    return tone+.4*slope+300*missed+100*extra


def prepare(row,folder,bank,windows):
    import torch
    case = row["id"]
    score = performance(folder/"midi"/f"{case}--inventory.mid",bank,PRELUDE)
    ref,syn = paired_windows(folder/"clean/grids",case)
    rate,pcm = wavfile.read(folder/"clips"/f"{case}--original.wav")
    if rate!=RATE:
        raise ValueError("Unexpected sample rate")
    spectrum = criterion(torch.tensor(pcm,device="cuda").float()/32768,
                         torch.tensor(ref,device="cuda"),windows)
    return row["text"],score,syn,contour(pcm,ref)[0],spectrum


def train(source,folder,seed,iterations,size,jobs,*,vowels=False):
    import torch
    from experiments.archive.gpu_synth import Oscillator
    if size<6 or jobs<1 or iterations<1:
        raise ValueError("Invalid search dimensions")
    bank = read_voice(source)
    audit_bank(source,bank,EXCLUDED)
    rows = inventory(folder)
    rng = np.random.default_rng(seed)
    rng.shuffle(rows)
    train_rows = [r for r in rows if r["track"]%5][:10]
    valid_rows = [r for r in rows if not r["track"]%5]
    if not train_rows or not valid_rows:
        raise ValueError("Missing inventory split")
    osc = Oscillator(bank,lambda name:pcm_file(source,name,raw=True))
    windows = grids()
    train_data,valid_data = [[prepare(r,folder,bank,windows) for r in part]
                             for part in (train_rows,valid_rows)]
    with TemporaryDirectory(dir=folder) as tmp, ProcessPoolExecutor(
            max_workers=jobs,initializer=initialize,initargs=(source,Path(tmp))) as pool:
        def evaluate(params,data):
            scores = list(pool.map(compile_trial,[(r[0],params) for r in data]))
            batch = osc.prepare(scores)
            mix = batch.render()
            raw = mix.cpu().numpy()
            loss = []
            for (_,old,anchors,ref,target),score,segment in zip(data,scores,batch.slices,strict=True):
                syn = transport(anchors,old,score)
                pitch = contour(raw[segment],syn)[0]
                output = criterion(mix[segment].float()/32768,torch.tensor(syn,device="cuda"),windows)
                loss.append([motion_error(ref,pitch),float(audio_loss(output,target))])
            tone,mel = np.mean(loss,axis=0)
            return round(float(tone+30*mel),5),round(float(tone),5),round(float(mel),5)

        start = [0.,0.,0.,0.,bank["phrase_model"]["glide_gain"]]
        mean = np.array([.5,0.,45.,0.,1.])
        low,high,initial = LOW,HIGH,WIDTH
        if vowels:
            if "vowel_register" not in bank["phrase_model"]:
                raise ValueError("Vowel search requires a calibrated voice")
            start.extend([0.,230.])
            mean = np.r_[mean,1.5,270.]
            low,high,initial = np.r_[LOW,0.,100.],np.r_[HIGH,3.,450.],np.r_[WIDTH,.9,95.]
        best = start
        width = initial.copy()
        history = []
        cache = {}
        for step in range(iterations):
            samples = rng.normal(mean,width,(size-1,len(mean))).clip(low,high).round(2)
            candidates = [best]+samples.tolist()
            for p in candidates:
                if tuple(p) not in cache:
                    cache[tuple(p)] = evaluate(p,train_data)
                    print("trial",p,cache[tuple(p)],flush=True)
            ranked = sorted(candidates,key=lambda p:cache[tuple(p)][0])
            best = ranked[0]
            top = np.asarray(ranked[:1+size//4])
            mean = .25*mean+.75*top.mean(0)
            width = np.maximum(.15*initial,.25*width+.75*top.std(0))
            history.append(best)
        validation = [(list(p),evaluate(list(p),valid_data))
                      for p in dict.fromkeys(map(tuple,[start,*history]))]
        winner = min(validation,key=lambda item:item[1][0])[0]
    return dict(seed=seed,iterations=iterations,size=size,history=history,
                training=[(list(p),v) for p,v in cache.items()],validation=validation,
                tracks=sorted({r["track"] for r in train_rows+valid_rows}),
                train=[r["id"] for r in train_rows],valid=[r["id"] for r in valid_rows],
                settings=settings(winner,bank["phrase_model"]))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("bank","folder","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--seed",type=int,default=611)
    cli.add_argument("--iterations",type=int,default=5)
    cli.add_argument("--size",type=int,default=10)
    cli.add_argument("--jobs",type=int,default=5)
    cli.add_argument("--vowels",action="store_true")
    args = cli.parse_args()
    result = train(args.bank,args.folder,args.seed,args.iterations,args.size,args.jobs,vowels=args.vowels)
    print(result["validation"])
    with args.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
