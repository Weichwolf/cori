#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Cross-entropy search over sample colour, BP12 and quantized MIDI controls."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d

from experiments.archive.articulation_loss import components, distance, region
from experiments.archive.bank import RATE, write_sample
from experiments.archive.book_cases import audit_bank
from experiments.archive.breath import cc_tables
from experiments.archive.build_bank import valid_cut
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.fit_pcm import criterion, grids, inventory, paired_windows
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, pcm_file, read_voice

# Four complementary bands in dB, cutoff, resonance, CC53 depth, CC2 contrast.
LOW = np.array([-3]*4+[82,0,0,40])
HIGH = np.array([3]*4+[120,40,32,165])
START = np.array([0]*4+[104,12,8,100])
WIDTH = np.array([1.25]*4+[8,9,8,25])


def colour(x,u):
    """Keep loops, low-level cuts, endpoints and samples without headroom intact."""
    y = x.astype(float)
    bands = np.zeros((len(y),4),np.float32)
    if u.get("loop") or u.get("inhale") or max(abs(y))<180:
        return bands
    rate = u.get("storage_rate",RATE)
    first,last = np.flatnonzero(y)[[0,-1]]
    t = np.arange(len(x))
    margin = np.minimum(t-first,last-t)
    fade = np.sin(.5*np.pi*np.clip((margin-8)/(.001*rate),0,1))**2
    smooth = [gaussian_filter1d(y,rate/(2*np.pi*f)) for f in (450,1600,4300)]
    bands[:] = np.diff([np.zeros_like(y),*smooth,y],axis=0).T*fade[:,None]
    # A uniform limiter per recording bounds all trials, including export.
    worst = .42*np.abs(bands).sum(1)
    scale = np.min((32767-np.abs(y))/np.maximum(worst,1))
    return bands*np.float32(np.clip(scale,0,1))


def gains(params):
    return np.array(10**(np.asarray(params[:4])/20)-1,np.float32)


def bounds(groups):
    return tuple(np.r_[np.tile(v[:4],groups),v[4:]] for v in (LOW,HIGH,START,WIDTH))


def population(score,seed,iterations,size,verbose=False,groups=1):
    if size<6 or iterations<1:
        raise ValueError("Expected at least six trials and one generation")
    rng = np.random.default_rng(seed)
    low,high,start,initial = bounds(groups)
    mean,width = start.astype(float),initial.copy()
    best = start.tolist()
    history = []
    for step in range(iterations):
        samples = rng.normal(mean,width,(size-1,len(mean))).clip(low,high)
        samples[:,:-4] = samples[:,:-4].round(2)
        samples[:,-4:] = samples[:,-4:].round()
        pool = [best]+[list(map(float,r[:-4]))+list(map(int,r[-4:])) for r in samples]
        losses = [score(p) for p in pool]
        elite = np.argsort(losses)[:size//4+1]
        best = pool[elite[0]]
        chosen = np.asarray(pool)[elite]
        mean = .3*mean+.7*chosen.mean(0)
        width = np.maximum(.12*initial,.3*width+.7*chosen.std(0))
        history.append(dict(step=step,loss=losses[elite[0]],params=best))
        if verbose:
            print(history[-1],flush=True)
    return history


def examples(folder,bank,rows,osc,windows):
    import torch
    scores,targets = [],[]
    for row in rows:
        case = row["id"]
        score = performance(folder/"midi"/f"{case}--inventory.mid",bank,PRELUDE)
        if score.get("filter_changes"):
            raise ValueError("Expected a static BP12 patch")
        scores.append(score)
        ref,syn = paired_windows(folder/"clean/grids",case)
        rate,audio = wavfile.read(folder/"clips"/f"{case}--original.wav")
        if rate!=RATE:
            raise ValueError("Unexpected calibration rate")
        target = criterion(torch.tensor(audio,device="cuda").float()/32768,
                           torch.tensor(ref,device="cuda"),windows)
        targets.append((torch.tensor(syn,device="cuda"),target))
    return osc.prepare(scores),targets


def audio_loss(output,target):
    return sum(w*(a-b).abs().mean() for w,a,b in
               zip((.22,.5,.28,.2),target,output,strict=True))


def objective(output,target,articulation):
    base = audio_loss(output,target)
    return .4*base+.6*distance(output,target) if articulation else base


def replay(source,folder,model):
    """Score recompiled SMFs at freshly aligned word positions after CPU playback."""
    import torch
    from functools import lru_cache
    from experiments.archive.intonation import mix_bent
    from experiments.archive.playback_contract import playback_patch

    bank = read_voice(source)
    audit_bank(source,bank,EXCLUDED)
    patch = playback_patch(bank)
    windows = grids()
    results,details = {},{}

    @lru_cache(maxsize=256)
    def load(name):
        return pcm_file(source,name,raw=True)

    for row in inventory(folder):
        case = row["id"]
        score = performance(folder/"midi"/f"{case}--inventory.mid",patch,PRELUDE)
        mix = mix_bent(score,load)
        ref,syn = paired_windows(folder/"clean/grids",case)
        rate,audio = wavfile.read(folder/"clips"/f"{case}--original.wav")
        if rate!=RATE:
            raise ValueError("Unexpected calibration rate")
        target = criterion(torch.tensor(audio,device="cuda").float()/32768,
                           torch.tensor(ref,device="cuda"),windows)
        output = criterion(torch.tensor(mix,device="cuda").float()/32768,
                           torch.tensor(syn,device="cuda"),windows)
        results[case] = float(objective(output,target,model.get("articulation",False)))
        if model.get("articulation"):
            details[case] = [float(audio_loss(output,target)),*components(output,target).tolist()]
    other = sorted(results.keys()-set(model["train"])-set(model["valid"]))
    for name,ids in (("train",model["train"]),("valid",model["valid"]),("other",other)):
        if ids:
            print(name,len(ids),np.mean([results[k] for k in ids]))
            if details:
                print("base, shape, motion, level, envelope",np.mean([details[k] for k in ids],axis=0))


def train(source,folder,seed,iterations,size,articulation=False,spectral_only=False):
    import torch
    from experiments.archive.gpu_synth import Oscillator
    bank = read_voice(source)
    audit_bank(source,bank,EXCLUDED)
    if (bank["parallel_bp12"]!=START[4:6].tolist() or bank["phrase_model"]["balance_depth"]!=8
            or bank["phrase_model"].get("cc_scale")):
        raise ValueError("Expected glide filter preset")
    rows = inventory(folder)
    rng = np.random.default_rng(seed)
    rng.shuffle(rows)
    def load(name):
        return np.asarray(pcm_file(source,name,raw=True),dtype=np.int16)

    osc = Oscillator(bank,load)
    base = osc.pcm.float()
    bands = torch.tensor(np.concatenate([colour(load(u["file"]),u) for u in bank["units"]]),device="cuda")
    groups = 3 if articulation else 1
    initial = bounds(groups)[2].tolist()
    if articulation:
        group_ids = torch.tensor(np.repeat([region(u) for u in bank["units"]],
                        [osc.offsets[u["file"]][1] for u in bank["units"]]),
                        device="cuda")[:,None]
    windows = grids()
    train_rows = [r for r in rows if r["track"]%5][:12]
    valid_rows = [r for r in rows if not r["track"]%5]
    if not train_rows or not valid_rows:
        raise ValueError("Missing inventory split")
    training = examples(folder,bank,train_rows,osc,windows)
    valid = examples(folder,bank,valid_rows,osc,windows)

    def loss(params,dataset=training):
        batch,targets = dataset
        if articulation:
            weights = torch.tensor(np.stack([gains(params[i:i+4]) for i in range(0,12,4)]),device="cuda")
            delta = (bands@weights.T).gather(1,group_ids).flatten()
        else:
            delta = bands@torch.tensor(gains(params),device="cuda")
        osc.pcm = torch.round(base+delta).short()
        lookup = cc_tables(*params[-2:])
        old = batch.scores
        batch.scores = [dict(s,parallel_bp12=params[-4:-2],
                         breath=[(t,lookup[2][v]) for t,v in s["breath"]],
                         balance=[(t,lookup[53][v]) for t,v in s.get("balance",[])]) for s in old]
        try:
            mix = batch.render().float()/32768
        finally:
            batch.scores = old
        errors = []
        for segment,(syn,target) in zip(batch.slices,targets,strict=True):
            output = criterion(mix[segment],syn,windows)
            errors.append(objective(output,target,articulation and not spectral_only))
        return float(torch.stack(errors).mean())

    baseline = loss(initial)
    print("initial",baseline,flush=True)
    history = population(loss,seed,iterations,size,verbose=True,groups=groups)
    candidates = [initial]+[h["params"] for h in history]
    validation = [loss(p,valid) for p in candidates]
    best = candidates[np.argmin(validation)]
    options = {"articulation":True} if articulation else {}
    if spectral_only:
        options["spectral_only"] = True
    return dict(**options,seed=seed,size=size,baseline=baseline,history=history,validation=validation,
                params=best,tracks=sorted({r["track"] for r in train_rows+valid_rows}),
                train=[r["id"] for r in train_rows],valid=[r["id"] for r in valid_rows])


def export(source,model,output,parts):
    params = model["params"]
    articulation = model.get("articulation",False)
    low,high,_,_ = bounds(3 if articulation else 1)
    if (not model["tracks"] or set(model["tracks"]) & EXCLUDED or len(params)!=len(low) or
            not all(isinstance(x,int) for x in params[-4:]) or not np.all((low<=params)&(params<=high))):
        raise ValueError("Invalid profile")
    bank = read_voice(source)
    audit_bank(source,bank,EXCLUDED)
    output.mkdir()
    (output/"units").mkdir()
    for name in ("stress.dict","pronunciation.dict","prosody.json","english.udpipe"):
        if (source/name).exists():
            shutil.copyfile(source/name,output/name)
    for name,key,value,part in (("bank","parallel_bp12",params[-4:-2],"patch"),
                                ("phrase-model","cc_scale",params[-2:],"midi")):
        data = json.loads((source/(name+".json")).read_bytes())
        if part in parts:
            data[key] = value
        (output/(name+".json")).write_text(json.dumps(data,ensure_ascii=False,separators=(",",":")))
    for u in bank["units"]:
        name = u["file"]
        if "pcm" not in parts:
            shutil.copyfile(source/name,output/name)
            continue
        x = np.asarray(pcm_file(source,name,raw=True),dtype=np.int16)
        offset = 4*region(u) if articulation else 0
        y = np.rint(x+colour(x,u)@gains(params[offset:])).astype("<i2")
        if not valid_cut(y):
            raise ValueError(f"Invalid sample {name}")
        write_sample(output/name,y.tobytes(),u["key"],u.get("storage_rate",RATE))
    print(audit_bank(output,read_voice(output),EXCLUDED))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source","profile"):
        cli.add_argument(name,type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fit",type=Path)
    mode.add_argument("--export",type=Path)
    mode.add_argument("--replay",type=Path)
    cli.add_argument("--parts",nargs="+",choices=["pcm","patch","midi"],default=["pcm","patch","midi"])
    cli.add_argument("--seed",type=int,default=611)
    cli.add_argument("--iterations",type=int,default=6)
    cli.add_argument("--size",type=int,default=12)
    cli.add_argument("--articulation",action="store_true",help="Fit three region classes and word contrast")
    cli.add_argument("--spectral-only",action="store_true",
                     help="Ablate the contrast terms in grouped training, retain them for replay")
    args = cli.parse_args()
    if args.spectral_only and not (args.fit and args.articulation):
        cli.error("--spectral-only requires --fit and --articulation")
    if args.fit:
        result = train(args.source,args.fit,args.seed,args.iterations,args.size,args.articulation,args.spectral_only)
        print(result["validation"],result["params"])
        with args.profile.open("x") as out:
            json.dump(result,out,indent=2,allow_nan=False)
    elif args.replay:
        replay(args.source,args.replay,json.loads(args.profile.read_bytes()))
    else:
        export(args.source,json.loads(args.profile.read_bytes()),args.export,args.parts)
