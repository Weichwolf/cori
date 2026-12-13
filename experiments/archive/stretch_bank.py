#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Apply word-level timing corrections to the interiors of shared PCM regions."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from experiments.archive.bank import RATE, sample_bytes
from experiments.archive.book_cases import audit_bank
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.finish_bank import write_fitted
from experiments.archive.phone_envelope import anchors_for
from experiments.archive.retime_regions import edit
from experiments.archive.speech import read_voice, pcm_file


def stretch(u, x, gain):
    if not gain or u.get("loop") or u.get("inhale"):
        return u,x
    rate = u.get("storage_rate",RATE)
    stride = RATE//rate
    marks = np.rint(np.array(anchors_for(u))/stride).astype(int)
    updates = np.zeros(len(marks),dtype=int)
    for j in range(len(marks)-1,0,-1):
        first,last = marks[j-1:j+1]
        change = gain*(last-first)
        if abs(change)>=rate*.0035:
            x,delta = edit(x,rate,first,last,change)
            updates[j] = stride*delta
    if not updates.any():
        return u,x
    shift = np.cumsum(updates)
    result = dict(u,stop=u["stop"]+int(shift[-1]),frames=len(x)*stride,
                  storage_bytes=sample_bytes(len(x)))
    if u.get("anchors"):
        result["anchors"] = (np.array(u["anchors"])+shift[1:-1]).tolist()
    return result,x


def build(source,model,output,depth):
    audit_bank(source,read_voice(source),EXCLUDED)
    fit = json.loads(model.read_bytes())
    if not fit["tracks"] or set(fit["tracks"])&EXCLUDED or not 0<depth<=2:
        raise ValueError("Invalid timing correction or training split")
    bank = json.loads((source/'bank.json').read_bytes())
    entries = []
    updates = []
    for u in bank["units"]:
        x = np.asarray(pcm_file(source,u["file"],raw=True),dtype="<i2")
        new,y = stretch(u,x,depth*fit["gains"].get(u["file"],0)/1000)
        updates.append(new["frames"]-u["frames"])
        entries.append((new,y))
    print(sum(delta>0 for delta in updates),"longer",sum(delta<0 for delta in updates),
          "shorter",round(sum(updates)/RATE,3),"net seconds")
    output.mkdir()
    (output/"units").mkdir()
    for name in ("phrase-model.json","prosody.json","pronunciation.dict","stress.dict","english.udpipe"):
        if (source/name).exists():
            shutil.copyfile(source/name,output/name)
    write_fitted(output,bank,entries,sum(p.stat().st_size for p in output.glob("*.json")))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source","model","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--depth",type=float,default=1.)
    args = cli.parse_args()
    build(args.source,args.model,args.output,args.depth)
