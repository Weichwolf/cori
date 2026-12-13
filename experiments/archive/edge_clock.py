#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Change the local source clock at voiced sample boundaries before packing."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.ndimage import map_coordinates

from experiments.archive.bank import RATE, join_weight, sample_bytes
from experiments.archive.book_cases import audit_bank
from experiments.archive.build_bank import valid_cut
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.finish_bank import write_fitted
from experiments.archive.loop_blend import blend
from experiments.archive.phone_envelope import anchors_for
from experiments.archive.vowel_loop import choose
from experiments.archive.speech import pcm_file, read_voice


def registers(context, centre):
    """Shrink per-edge median predicted registers toward a common speaking pitch."""
    observations = defaultdict(list)
    for row in context:
        track = row["track"]
        if not 0<track<100 or track in EXCLUDED or not row["id"].startswith(f"{track:02}-"):
            raise ValueError("Expected Frankenstein inventory holds")
        for left,mid,right,hz,_ in row["holds"]:
            if not 100<hz<400:
                raise ValueError("Invalid predicted pitch")
            for key in ((left,-1),(mid,0),(mid,-1),(right,0)):
                observations[key].append(hz)
    result = {}
    for key,values in observations.items():
        cents = 1200*np.log2(np.median(values)/centre)
        delta = np.clip(cents*len(values)/(len(values)+10),-125,125)
        result[key] = float(centre*np.exp2(delta/1200))
    return result


def retime(unit, pcm, depth, centre, full=False, targets=None, *, selective=False):
    if (unit.get("loop") and not full) or unit.get("inhale"):
        return unit,pcm
    rate = unit.get("storage_rate",RATE)
    scale = RATE//rate
    anchors = np.array(anchors_for(unit))
    positions = np.arange(len(pcm))*scale
    correction = np.zeros(len(pcm))
    tolerance = 0 if selective else (12 if full else 35)
    for i,key in [(0,"pitch_start"),(-1,"pitch_end")]:
        pitch = unit[key]
        if not 145<pitch<305 or join_weight(unit["phones"][i])<=1:
            continue
        if selective and (not targets or (unit["file"],i) not in targets):
            continue
        goal = targets.get((unit["file"],i),centre) if targets else centre
        cents = 1200*np.log2(pitch/goal)
        error = np.sign(cents)*np.clip(abs(cents)-tolerance,0,400 if full else 235)
        width = min(.045*RATE,(anchors[-1]-anchors[0])*.5)
        fade = np.clip((abs(positions-anchors[i])/width-.28)/.72,0,1)
        correction += depth*error*(.5+.5*np.cos(np.pi*fade))
    if unit.get("loop"):
        correction = np.interp(positions,anchors,np.interp(anchors,positions,correction))
    if abs(correction).max()<5:
        return unit,pcm
    clock = np.exp2(correction/1200)
    times = np.r_[0,np.cumsum(.5*(clock[:-1]+clock[1:]))]
    index = np.interp(np.arange(round(times[-1])+1),times,np.arange(len(pcm)))
    x = map_coordinates(pcm.astype(float),[index],order=3)
    first,last = np.flatnonzero(pcm)[[0,-1]]
    x[(index<first)|(index>last)] = 0
    result = np.rint(x*min(1,32767/max(abs(x).max(),1))).astype("<i2")
    if not valid_cut(result):
        return unit,pcm
    marks = np.rint(np.interp(anchors,positions,times)*scale).astype(int)
    factors = np.interp(anchors,positions,clock)
    new = dict(unit,frames=len(result)*scale,storage_bytes=sample_bytes(len(result)),
               start=int(marks[0]),stop=int(marks[-1]),
               pitch_start=round(float(unit["pitch_start"]/factors[0]),2),
               pitch_end=round(float(unit["pitch_end"]/factors[-1]),2))
    if unit.get("anchors"):
        new["anchors"] = (marks[1:-1]-marks[0]).tolist()
        new["pitch_anchors"] = [round(p/f) for p,f in zip(unit["pitch_anchors"],factors[1:-1],strict=True)]
    if unit.get("loop"):
        pair = choose(result,new)
        if not pair:
            return unit,pcm
        new["loop"] = pair
        result = blend(result,pair)
    return new,result


def build(source,output,depth,centre,full=False,context=None,*,edge_targets=None):
    audit_bank(source,read_voice(source),EXCLUDED)
    if not 0<depth<=1 or not 180<=centre<=250:
        raise ValueError("Invalid clock limits")
    bank = json.loads((source/'bank.json').read_bytes())
    targets = registers(json.loads(context.read_bytes()),centre) if context else edge_targets
    entries = []
    changed = 0
    for u in bank["units"]:
        x = np.asarray(pcm_file(source,u["file"],raw=True),dtype="<i2")
        entry = retime(u,x,depth,centre,full,targets,selective=edge_targets is not None)
        changed += entry[0] is not u
        entries.append(entry)
    print(changed,"retimed")
    output.mkdir()
    (output/"units").mkdir()
    for name in ("phrase-model.json","prosody.json","pronunciation.dict","stress.dict","english.udpipe"):
        if (source/name).exists():
            shutil.copyfile(source/name,output/name)
    write_fitted(output,bank,entries,sum(p.stat().st_size for p in output.glob("*.json")))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("source","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--depth",type=float,default=.75)
    cli.add_argument("--centre",type=float,default=214)
    cli.add_argument("--full",action="store_true")
    cli.add_argument("--context",type=Path)
    args = cli.parse_args()
    build(args.source,args.output,args.depth,args.centre,args.full,args.context)
