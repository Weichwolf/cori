#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare coherent and residual band power per word on independently timed readings."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.source_cache import measure, VALID, WORK, STEP, RATE
from experiments.neural.paragraph_playback import records
from experiments.neural.transition_playback import word_clock, reference, paired
from experiments.neural.source_trials import errors


def means(wave, rate, centres, words, n):
    bands, _ = measure(torch.tensor(wave,dtype=torch.float32), rate, torch.tensor(centres))
    ids = torch.tensor(words,dtype=torch.long)
    count = torch.bincount(ids,minlength=n)
    if len(count) != n or not count.all():
        raise ValueError("Missing word energy")
    avg = torch.zeros(n,6,2).index_add_(0,ids,bands)/count[:,None,None]
    return avg/avg.sum((1,2)).mean().clamp_min(1e-10)


def score(folder, modes):
    work = WORK/"dash-joins"
    inventory = list(records(work))
    reports = {m:json.loads((folder/m/"report.json").read_bytes())["cases"] for m in modes}
    for name, group, text, _ in inventory:
        key = f"{name}-{group[0][0]}"
        if int(name.split("-")[0]) not in VALID:
            raise ValueError("Validation only")
        for mode in modes:
            if reports[mode][key]["text"] != text or not (folder/mode/(key+".wav")).exists():
                raise ValueError("Incomplete playback")
    metrics = ("bands","split","share","profile")
    rows = []
    for name, group, text, q in inventory:
        key = f"{name}-{group[0][0]}"
        reference(name,group,folder/(key+".wav"),work)
        a,b,i,j = group[0][0],group[-1][1],group[0][2],group[-1][3]
        with np.load(work/"control-all"/(name+".npz")) as data:
            idx = data["idx"][a:b]
            ids = data["onset"][i:j].cumsum()[idx-i]-1
            use = (ids>=0) & (data["labels"][idx] != "#")
            target = means(data["x"][a*160:b*160],16000,np.flatnonzero(use)*160+80,ids[use],len(q))
        frames = np.load(folder/(key+".npy"))
        words = word_clock(frames)
        active = (words>=0) & (frames[:,2] != 1)
        row = dict(key=key, words=len(q), **{m:{} for m in metrics})
        for mode in modes:
            rate,y = wavfile.read(folder/mode/(key+".wav"))
            if rate != RATE or len(y) != len(frames)*STEP:
                raise ValueError("Waveform clock mismatch")
            pred = means(y.astype(float)/32768, rate,np.flatnonzero(active)*STEP,words[active],len(q))
            result = errors(target[None],pred[None],torch.zeros_like(pred)[None],
                            torch.ones(1,len(q),dtype=torch.bool))
            for field,value in zip(metrics,result[:4],strict=True):
                row[field][mode] = float(value)
        rows.append(row)
    print("passages, words",len(rows),sum(r["words"] for r in rows))
    (folder/"scores.json").write_text(json.dumps(rows,indent=2))
    for field in metrics:
        for mode in modes:
            avg = np.mean([r[field][mode] for r in rows])
            wins = paired(rows,field,"base",mode)
            worst = max(rows,key=lambda r:r[field][mode]-r[field]["base"])["key"]
            print(field,mode,round(avg,5),wins,worst)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("models",nargs="+")
    args = cli.parse_args()
    torch.set_num_threads(1)
    score(args.folder,["base",*args.models])
