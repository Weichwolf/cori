#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Flag repeated runs of minimum-duration phones in intact training words."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK
from training.corpus.splits import VALID
from training.corpus.control_data import check


def candidates(work):
    stats = defaultdict(list)
    for name, spans in json.loads((work/"clause-units.json").read_bytes()).items():
        track = int(name.split("-")[0])
        check(dict(id=name,track=track,role="inventory"))
        if track in VALID:
            continue
        with np.load(work/"control-all"/(name+".npz")) as data:
            labels = data["labels"].tolist()
            onset = data["onset"]
            lengths = np.bincount(data["idx"],minlength=len(labels))
        for _,_,i,j,words,_,_ in spans:
            starts = list(i+np.flatnonzero(onset[i:j]))+[j]
            for word,a,b in zip(words,starts[:-1],starts[1:],strict=True):
                while b > a and labels[b-1] == "#":
                    b -= 1
                if b-a >= 3:
                    stats[word,tuple(labels[a:b])].append((name,lengths[a:b]))
    for (word,phones),records in stats.items():
        if len(records) < 3:
            continue
        counts = np.stack([v for _,v in records])
        floor = (counts <= 3) & (counts > 0)
        runs = np.lib.stride_tricks.sliding_window_view(floor,3,axis=1).all(-1)
        index = runs.sum(0).argmax()
        hits = int(runs[:,index].sum())
        if hits >= 3 and 2*hits >= len(records):
            yield hits/len(records),hits,word,phones,index,[name for name,_ in records]


if __name__ == "__main__":
    for rate,hits,word,phones,index,names in sorted(candidates(WORK/"dash-joins"),reverse=True):
        print(round(rate,2),hits,word," ".join(phones),index,names[:3])
