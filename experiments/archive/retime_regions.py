#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Adjust recorded phone lengths by overlapping similar cycles during bank construction."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from experiments.archive.bank import RATE, sample_bytes, write_sample
from experiments.archive.book_cases import audit_bank
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.phone_timing import locate
from experiments.archive.speech import pcm_file, read_voice


def edit(signal, rate, first, last, requested):
    """Select two similar windows inside one phone, protecting both sample edges."""
    width = round(.008*rate)
    margin = round(.004*rate)
    left = max(first,margin)
    right = min(last,len(signal)-margin)
    length = right-left
    goal = min(abs(requested), length*(.45 if requested>0 else .30), .025*rate)
    if goal < .003*rate:
        return signal, 0
    # Search within 3 ms of the desired change. Adjacent glottal cycles
    # rarely align at precisely the requested frame count.
    low = max(round(.0025*rate), round(goal-.003*rate))
    high = min(length-width, round(goal+.003*rate))
    if high < low:
        return signal, 0
    step = max(1,round(.0015*rate))
    x = signal[left:right].astype(float)
    windows = np.lib.stride_tricks.sliding_window_view(x,width)
    energy = np.einsum("ij,ij->i",windows,windows)
    starts = np.arange(0,len(windows)-low,step)
    if not len(starts):
        return signal, 0
    # Correlate all lags with each start using a single matrix multiply.
    cross = windows[starts] @ windows[low:].T
    score = 2*cross / (energy[starts,None]+energy[None,low:]+1)
    lag = low + np.arange(score.shape[1])[None,:] - starts[:,None]
    score -= .12*((lag-goal)/(.003*rate))**2
    score[(lag<low)|(lag>high)] = -np.inf
    i,j = np.unravel_index(score.argmax(),score.shape)
    if score[i,j]<.72 or energy[starts[i]] < width*120**2:
        return signal, 0
    a,b = left+int(starts[i]), left+low+int(j)
    if requested>0:
        a,b = b,a
    mix = .5-.5*np.cos(np.linspace(0,np.pi,width))
    blend = np.rint(signal[a:a+width]*(1-mix)+signal[b:b+width]*mix).astype("<i2")
    return np.concatenate([signal[:a],blend,signal[b+width:]]), a-b


def candidate(unit, pcm, targets, fractions, depth):
    rate = unit.get("storage_rate",RATE)
    stride = RATE//rate
    start = unit["start"]
    marks = np.array([start,*[start+a for a in unit.get("anchors",[])],unit["stop"]])
    cuts = np.rint((marks[:-1]+np.diff(marks)*fractions)/stride).astype(int)
    bounds = [round(start/stride),*cuts,round(unit["stop"]/stride)]
    if len(targets) != len(bounds)-1 or np.any(np.diff(bounds)<0):
        raise ValueError("Inconsistent phone lengths")
    updates = np.zeros(len(targets),dtype=int)
    # Work backwards to preserve the source coordinates of earlier phones.
    for i in reversed(range(len(targets))):
        a,b = bounds[i:i+2]
        difference = targets[i]/stride-(b-a)
        if abs(difference) < .009*rate:
            continue
        pcm, delta = edit(pcm,rate,a,b,depth*difference)
        updates[i] = delta*stride
    net = int(updates.sum())
    changed = dict(unit,frames=unit["frames"]+net,stop=unit["stop"]+net,
                   storage_bytes=sample_bytes(len(pcm)))
    if "anchors" in unit:
        # Each internal anchor represents a phone centre.
        shift = np.cumsum(updates)-updates/2
        changed["anchors"] = np.rint(np.array(unit["anchors"])+shift[1:-1]).astype(int).tolist()
    return changed, pcm, int(abs(updates).sum())


def build(corpus, source, targets, dest, depth):
    audit_bank(source,read_voice(source),RESERVED)
    manifest = json.loads((source/'bank.json').read_bytes())
    units = manifest["units"]
    positions = locate(corpus,units)
    candidates = []
    for i,u in enumerate(units):
        if u["file"] not in targets or "loop" in u or u.get("inhale"):
            continue
        count, requested = targets[u["file"]]
        if count < 4:
            continue
        samples = np.asarray(pcm_file(source,u["file"],raw=True))
        v, pcm, change = candidate(u,samples,requested,positions[u["file"]],depth)
        if change:
            cost = v["storage_bytes"]-u["storage_bytes"]
            priority = count*change/max(1,cost)
            candidates.append((cost,priority,i,v,pcm))
    # Spend the pages freed by shortening long regions on frequently played
    # regions. Never grow the original allocation, even by a single page.
    remaining = 0
    replacements = {}
    for cost,_,i,v,pcm in sorted(candidates,key=lambda x:(x[0]>0,-x[1])):
        if cost<=remaining:
            replacements[i] = pcm
            units[i] = v
            remaining -= cost
    dest.mkdir(parents=True)
    (dest/"units").mkdir()
    for name in ("phrase-model.json","prosody.json","pronunciation.dict"):
        shutil.copyfile(source/name,dest/name)
    for i,u in enumerate(units):
        path = u["file"]
        if i in replacements:
            write_sample(dest/path,replacements[i].tobytes(),u["key"],u.get("storage_rate",RATE))
        else:
            shutil.copyfile(source/path,dest/path)
    manifest.pop("diphones_not_stored",None)
    manifest["pcm_bytes"] = sum(2*u["frames"]*u.get("storage_rate",RATE)//RATE for u in units)
    for key in ("sample_page_bytes","worst_case_footprint_bytes"):
        manifest[key] -= remaining
    (dest/'bank.json').write_text(json.dumps(manifest,ensure_ascii=False,separators=(",",":")))
    print(len(replacements),"modified out of",len(candidates),"candidates")
    print(audit_bank(dest,read_voice(dest),RESERVED))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("requests",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--depth",type=float,default=.7)
    args = parser.parse_args()
    if not 0 < args.depth <= 1:
        parser.error("Depth must be in (0,1]")
    build(args.corpus,args.bank,json.loads(args.requests.read_bytes()),args.output,args.depth)
