#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Learn a guarded pitch residual on aligned inventory MIDI playback."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from experiments.archive.book_cases import audit_bank
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.expressive_midi import HOP
from experiments.archive.fit_pcm import inventory, paired_windows
from experiments.archive.midi_speech import performance
from experiments.archive.pitch_feedback import contour
from experiments.archive.speech import PRELUDE, Voice, compile_voice, read_voice, to_midi
from inference.frontend.lexicon import read_lexicon


def probes(source,folder):
    bank = read_voice(source)
    audit_bank(source,bank,EXCLUDED)
    if bank["phrase_model"].get("wheel_residual"):
        raise ValueError("Expected an uncorrected base voice")
    voice = Voice(bank,read_lexicon(source/"pronunciation.dict"))
    captured = []
    voice.expression.observe_wheel = lambda x,room: captured.append((x,room))
    with TemporaryDirectory(dir=folder) as scratch:
        path = Path(scratch)/"check.mid"
        for row in inventory(folder):
            case = row["id"]
            score = compile_voice(row["text"],voice,source)
            to_midi(score,path)
            if path.read_bytes()!=(folder/"midi"/(case+"--inventory.mid")).read_bytes():
                raise ValueError(f"MIDI calibration mismatch for {case}")
            (x,room), = captured
            captured.clear()
            played = performance(path,bank,PRELUDE)
            ref,syn = paired_windows(folder/"clean/grids",case)
            def pitch(name,t):
                rate,pcm = wavfile.read(folder/"clips"/(case+"--"+name+".wav"))
                if rate!=RATE or pcm.ndim!=1:
                    raise ValueError("Unexpected waveform")
                return contour(pcm,t)[0]
            a,b = pitch("original",ref),pitch("inventory",syn)
            if [n["file"] for n in played["events"]]!=[n["file"] for n in score["events"]]:
                raise ValueError("Mismatched sample sequence")
            def attacks(s):
                return [e["at"] for e in s["events"]]+[s["frames"]]
            local = np.interp(syn,attacks(played),attacks(score))/HOP-.5
            taps = local.round().astype(int)[:,None]+np.arange(-4,5)
            blur = np.exp(-.5*((taps-local[:,None])/1.25)**2)
            blur /= blur.sum(1,keepdims=True)
            taps = taps.clip(0,len(x)-1)
            yield x[taps],room.T[taps],blur,a,b,np.full(len(a),row["track"])


def fit(arrays,spread):
    import torch
    tracks = set(arrays[-1].tolist())
    if not tracks or tracks & EXCLUDED or min(tracks)<1 or max(tracks)>=100:
        raise ValueError("Expected inventory tracks")
    if not np.isfinite(spread) or spread<0:
        raise ValueError("Expected nonnegative spread penalty")
    x,room,blur,ref,base,track = [torch.as_tensor(a,device="cuda",dtype=torch.float64) for a in arrays]
    good = (ref.abs()<850)&(base.abs()<850)
    train,valid = good&(track%5!=0),good&(track%5==0)
    if not train.any() or not valid.any():
        raise ValueError("Missing inventory split")
    def subset(mask):
        idx, = torch.where(mask)
        edges, = torch.where(mask[3:]&mask[:-3]&(torch.arange(len(mask)-3,device="cuda")%12<9))
        return idx,edges
    train,valid = subset(train),subset(valid)
    w = torch.zeros(x.shape[-1],dtype=x.dtype,device=x.device,requires_grad=True)
    optimizer = torch.optim.Adam([w],lr=1.5)
    def predict(weights):
        move = 150*torch.tanh((x@weights)/150)
        return base+(move.clamp(room[:,:,0],room[:,:,1])*blur).sum(1)
    def cost(y,rows):
        idx,edge = rows
        error = y[idx]-ref[idx]
        slope = (y[edge+3]-y[edge])-(ref[edge+3]-ref[edge])
        width = y[idx].std()-ref[idx].std()
        return ((error.square()+60**2).sqrt().mean()
                +.35*(slope.square()+40**2).sqrt().mean()+spread*width.square()/200)
    def report(y,rows):
        ids = rows[0]
        a,b = ref[ids],y[ids]
        return [len(ids),*[round(float(r),3) for r in (a.mean(),b.mean(),a.std(),b.std(),
                   (a-b).abs().mean(),(a-b).abs().median(),torch.corrcoef(torch.stack([a,b]))[0,1])]]
    best = None
    for epoch in range(201):
        if epoch%5==0:
            with torch.no_grad():
                rounded = (w*10).round()/10
                y = predict(rounded)
                v = float(cost(y,valid))
                if best is None or v<best[0]:
                    best = v,epoch,rounded.tolist()
        if epoch<200:
            optimizer.zero_grad()
            loss = cost(predict(w),train)+.00045*w.square().sum()
            loss.backward()
            optimizer.step()
    v,epoch,weights = best
    print("spread",spread,"epoch",epoch,"validation",v)
    y = predict(torch.tensor(weights,device=x.device,dtype=x.dtype))
    for rows in (train,valid):
        print("base",report(base,rows),"predicted",report(y,rows))
    return dict(weights=[round(w,1) for w in weights],tracks=sorted(tracks))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("source","folder","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--spread",type=float,nargs="+",default=[0.,.8,.25])
    args = cli.parse_args()
    arrays = [np.concatenate(col) for col in zip(*probes(args.source,args.folder),strict=True)]
    result = [fit(arrays,s) for s in args.spread]
    with args.output.open("x") as out:
        json.dump(result,out,allow_nan=False)
