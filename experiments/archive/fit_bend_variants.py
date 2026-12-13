#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Spend redundant recording slots on alternative vowel envelopes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

import numpy as np

from experiments.archive.bank import RATE, write_sample
from inference.frontend.text import VOWELS
from experiments.archive.bend_envelope import prepare
from experiments.archive.bend_variants import weights
from experiments.archive.book_cases import audit_bank
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.finish_bank import serialize
from experiments.archive.intonation import header_pitch
from experiments.archive.performed_bends import train
from experiments.archive.speech import pcm_file, read_voice


def offers(curves,weight):
    """Fit one centroid per direction with a fixed neutral option."""
    means = curves@weight/weight.sum()
    for sign in (-1,1):
        centre = 180*sign
        for _ in range(10):
            keep = abs(means-centre)<abs(means)
            if keep.sum()<3:
                break
            updated = round(float(means[keep].mean()))
            if centre==updated:
                gain = np.maximum(0,means**2-(means-centre)**2)
                yield float(gain.sum()*weight.sum()),centre,curves[keep].mean(axis=0)*weight
                break
            centre = updated


def allocate(units,profiles,max_uses):
    if type(max_uses) is not int or max_uses<0:
        raise ValueError("Expected a nonnegative usage limit")
    groups = defaultdict(list)
    counts = [len(profiles.get(u["file"],())) for u in units]
    for i,u in enumerate(units):
        if not any(k in u for k in ("inhale","loop","word_mask","lexemes","held_take","aspirated")):
            groups[tuple(u["phones"])].append(i)
    donors = {i for group in groups.values() for i in sorted(group,key=counts.__getitem__)[:-1]
              if counts[i]<=max_uses}
    candidates = []
    for i,u in enumerate(units):
        if (i in donors or counts[i]<6 or "loop" in u or
                not any(p[0] in VOWELS for p in u["phones"])):
            continue
        for gain,centre,curve in offers(profiles[u["file"]],weights(u)):
            candidates.append((gain/u["storage_bytes"],i,centre,curve))
    # Use shorter variants first per unit of expected improvement. Keep
    # enough page savings for the extra metadata in the new manifest.
    spare = 0
    for _,base,centre,curve in sorted(candidates,reverse=True,key=lambda r:r[:3]):
        u = units[base]
        available = []
        for i in sorted(donors):
            try:
                header_pitch(units[i]["key"],u.get("storage_rate",RATE),96)
            except ValueError:
                continue
            delta = units[i]["storage_bytes"]-u["storage_bytes"]-160
            if spare+delta>=0:
                available.append((counts[i],-delta,i))
        if available:
            _,cost,slot = min(available)
            spare -= cost
            donors.remove(slot)
            yield slot,base,centre,curve


def split_profiles(entries,profiles):
    """Partition training attacks by the same nearest-centre rule as the compiler."""
    slots = defaultdict(list)
    for i,(u,_) in enumerate(entries):
        if "variant" in u:
            base,centre = u["variant"]
            slots[base].append((i,centre))
    result = {}
    for i,(unit,_) in enumerate(entries):
        if "variant" in unit or unit["file"] not in profiles:
            continue
        curves = profiles[unit["file"]]
        if i not in slots:
            result[i] = curves
            continue
        w = weights(unit)
        means = curves@w/w.sum()
        choices = [(i,0),*slots[i]]
        selected = np.argmin([abs(means-c) for _,c in choices],axis=0)
        for j,(slot,_) in enumerate(choices):
            if (selected==j).any():
                result[slot] = curves[selected==j]
    return result


def build(source,dest,profiles,tracks,max_uses,depth,mode="analytic"):
    if not tracks or set(tracks)&EXCLUDED or not 0<=depth<=1:
        raise ValueError("Invalid training tracks or correction depth")
    if mode not in ("analytic","single","split"):
        raise ValueError("Unknown envelope fitting mode")
    bank = json.loads((source/'bank.json').read_bytes())
    if bank.get("bend_range")!=3 or bank.get("osc_detune")!=96:
        raise ValueError("Expected three semitones and detune 96")
    model = json.loads((source/"phrase-model.json").read_bytes())
    if "bend_variants" in model or not model.get("din_schedule"):
        raise ValueError("Expected a serially scheduled base bank")
    audit_bank(source,read_voice(source),EXCLUDED)
    units = bank["units"]
    entries = [(u,np.asarray(pcm_file(source,u["file"],raw=True),dtype="<i2")) for u in units]
    count = removed = 0
    chosen = allocate(units,profiles,max_uses) if mode!="single" else ()
    for slot,base,centre,curve in chosen:
        address = {k:units[slot][k] for k in ("file","key","selector","velocity")}
        variant = dict(units[base],**address,variant=[base,centre])
        pcm = entries[base][1]
        if mode=="analytic":
            pcm = prepare(pcm,variant.get("storage_rate",RATE),curve,depth)
        entries[slot] = variant,pcm
        removed += len(profiles.get(units[slot]["file"],()))
        count += 1
    if not count and mode!="single":
        raise ValueError("No viable alternate addresses")
    if mode in ("single","split"):
        from experiments.archive.warp_envelope import fit
        fit(entries,split_profiles(entries,profiles),depth)
    dest.mkdir()
    (dest/"units").mkdir()
    for name in ("prosody.json","pronunciation.dict","stress.dict","english.udpipe"):
        shutil.copyfile(source/name,dest/name)
    model["bend_variants"] = dict(tracks=sorted(tracks),enabled=bool(count))
    (dest/"phrase-model.json").write_text(json.dumps(model,ensure_ascii=False,separators=(",",":")))
    for u,pcm in entries:
        write_sample(dest/u["file"],pcm.tobytes(),u["key"],u.get("storage_rate",RATE))
    (dest/'bank.json').write_bytes(serialize(bank,entries))
    print(count,"variants",removed,"training attacks displaced")
    print(audit_bank(dest,read_voice(dest),EXCLUDED))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","source","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--jobs",type=int,default=5)
    cli.add_argument("--max-uses",type=int,default=1)
    cli.add_argument("--depth",type=float,default=1.)
    cli.add_argument("--mode",choices=("analytic","single","split"),default="analytic")
    args = cli.parse_args()
    tracks = {c["track"] for c in json.loads((args.corpus/"clips.json").read_bytes()) if c["track"]<100}
    if not tracks or tracks&EXCLUDED or args.jobs<1 or args.output.exists():
        cli.error("Expected inventory tracks, positive job count and a new output")
    audit_bank(args.source,read_voice(args.source),EXCLUDED)
    profiles = train(args.corpus,args.source,20,args.jobs)
    build(args.source,args.output,profiles,tracks,args.max_uses,args.depth,args.mode)
