#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze complete passages with long clauses or headings and measure internal gaps."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.paragraph_playback import records
from experiments.neural.transition_playback import WORK, VALID, freeze, reference, word_clock, RATE, STEP, paired
from inference.models.reading_paragraphs import unmarked


def score(work, folder, data, models):
    results = []
    for key, (name, group, text, q) in data.items():
        if int(name.split("-")[0]) not in VALID:
            raise ValueError("Validation only")
        reference(name,group,folder/(key+".wav"),work)
        predictions = {}
        for mode in models:
            x = np.load(folder/mode/(key+".npy"))
            words = word_clock(x)
            predictions[mode] = np.bincount(words[(x[:,2] == 1) & (words>=0)],minlength=len(q))*1000*STEP/RATE
        layout = unmarked(text,{2:2,3:3})
        offset = 0
        with np.load(work/"control-all"/(name+".npz")) as d:
            idx,onset,labels = d["idx"],d["onset"],d["labels"]
        for _,_,i,j,words,_,_ in group:
            starts = np.flatnonzero(onset[i:j])+i
            if len(words)>=18:
                for n in range(2,len(words)-1):
                    k = starts[n]-1
                    gap = int((idx==k).sum()*10) if labels[k] == "#" else 0
                    pos = offset+n
                    errors = {m:float(v[pos-1]-gap) for m,v in predictions.items()}
                    results.append(dict(key=key, after=words[n-1], index=pos, layout=pos in layout,
                                        gap=gap, errors=errors))
            offset += len(words)
    (folder/"scores.json").write_text(json.dumps(results,indent=2))
    print("layout", [r for r in results if r["layout"]])
    for mode in models:
        for rows in (results,[r for r in results if not r["layout"]]):
            errors = np.array([r["errors"][mode] for r in rows])
            ref = np.array([r["gap"] for r in rows])
            chosen = errors+ref>35
            print(mode,len(rows),int((ref>=120).sum()),int(chosen.sum()),int((chosen & (ref>=120)).sum()),
                  int((chosen & (ref<=35)).sum()),round(abs(errors).mean(),3),
                  paired(rows,"errors",models[0],mode))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("models",type=Path,nargs="+")
    args = cli.parse_args()
    torch.set_num_threads(1)
    work = WORK/"dash-joins"
    data = {f"{n}-{g[0][0]}":(n,g,t,q) for n,g,t,q in records(work, long_clauses=True)}
    args.folder.mkdir()
    (args.folder/"scripts.json").write_text(json.dumps({k:v[2] for k,v in data.items()},indent=2))
    for folder in args.models:
        state = torch.load(folder/"attention.pt", weights_only=True, map_location="cpu")
        freeze(state,data,args.folder/folder.name)
        print("frozen",folder.name,len(data),flush=True)
    score(work,args.folder,data,[p.name for p in args.models])
