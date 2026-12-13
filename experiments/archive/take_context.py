#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Mark the word boundaries crossed by replacement recordings."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

from experiments.archive.bank import RATE
from inference.frontend.text import WORD
from experiments.archive.book_cases import audit_bank
from training.corpus.alignment_io import read_tier
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import read_voice


def mask(anchors,starts):
    """Bit i marks a word start between the ith and next phone centres."""
    return sum(1<<i for i,(a,b) in enumerate(zip(anchors,anchors[1:]))
               if any(a<t<=b for t in starts))


def mark(rows,grids,units):
    if not rows or any(r["role"]!="inventory" or r["track"] in RESERVED for r in rows):
        raise ValueError("Expected inventory chapters")
    waiting = defaultdict(list)
    for u in units:
        waiting[u["track"]].append(u)
    for row in rows:
        track = row["track"]
        first = round(row["offset_seconds"]*RATE)
        end = first+round(row["duration"]*RATE)
        pending = [u for u in waiting[track] if first<=u["source_start"] and u["source_stop"]<=end]
        if not pending:
            continue
        starts = [first+round(a*RATE) for a,b,w in read_tier(grids/(row["id"]+".TextGrid"),"words")
                  if WORD.fullmatch(w)]
        for u in pending:
            a = u["source_start"]
            u["word_mask"] = mask([a,*(a+t for t in u["anchors"]),u["source_stop"]],starts)
            waiting[track].remove(u)
    if any(waiting.values()):
        raise ValueError("Missing source grid for a replacement")


def build(corpus,base,source,dest):
    for folder in (base,source):
        audit_bank(folder,read_voice(folder),RESERVED)
    data = json.loads((source/'bank.json').read_bytes())
    before = json.loads((base/'bank.json').read_bytes())
    prior = {u["file"]:u for u in before["units"]}
    changed = [u for u in data["units"] if any(u[k]!=prior[u["file"]][k]
               for k in ("track","source_start","source_stop"))]
    mark(json.loads((corpus/"clips.json").read_bytes()),corpus/"textgrids",changed)
    dest.mkdir()
    for f in source.iterdir():
        if f.name=='bank.json':
            continue
        if f.is_dir():
            shutil.copytree(f,dest/f.name)
        else:
            shutil.copyfile(f,dest/f.name)
    (dest/'bank.json').write_text(json.dumps(data,ensure_ascii=False,separators=(",",":")))
    print(len(changed),audit_bank(dest,read_voice(dest),RESERVED))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("corpus","base","source","dest"):
        parser.add_argument(field,type=Path)
    args = parser.parse_args()
    build(args.corpus,args.base,args.source,args.dest)
