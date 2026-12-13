#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Distinguish the UK alignment dictionary's dental and alveolar D recordings."""

import argparse
import json
import math
from pathlib import Path
import re
import shutil

from inference.frontend.text import VOWELS


def targets_for(phones,words):
    """Match the ordered TH and D spellings, leaving explicit fricatives intact."""
    targets = set()
    for a,b,word in words:
        if "th" not in word:
            continue
        positions = [j for j in range(a,b+1) if phones[j] in ("d","θ","ð")]
        letters = re.findall("th|d+",word)
        if len(letters)==len(positions):
            targets.update(i for i,text in zip(positions,letters,strict=True)
                           if text=="th" and phones[i]=="d")
        elif positions and "d" not in word:
            targets.update(i for i in positions if phones[i]=="d")
    return targets


def penalty(unit,targets,index,releases=(),extra=0.):
    """Each diphone owns half of each endpoint."""
    last = len(unit["phones"])-1
    return sum((.5 if j in (0,last) else 1.) +
               (extra if j<last and index+j in releases else 0.)
               for j,dental in unit["dentals"] if dental!=((index+j) in targets))


def release_positions(phones,words):
    return {j for a,b,_ in words for j in range(a,b)
            if phones[j]=="d" and phones[j+1][0] in VOWELS}


def build(corpus,source,output,cost):
    from experiments.archive.book_cases import audit_bank
    from training.corpus.corpus_split import EXCLUDED
    from experiments.archive.lateral import labels, encode
    from experiments.archive.speech import read_voice

    if not math.isfinite(cost) or cost<0:
        raise ValueError("Expected a nonnegative dental cost")
    bank = read_voice(source)
    audit_bank(source,bank,EXCLUDED)
    tags = labels(corpus,bank["units"],"d")
    masks = encode(tags,"d̪")
    model = bank["phrase_model"]
    model.update(dental_d=masks,dental_cost=cost)
    output.mkdir()
    shutil.copytree(source/"units",output/"units")
    for name in ('bank.json',"stress.dict","pronunciation.dict","prosody.json","english.udpipe"):
        if (source/name).exists():
            shutil.copyfile(source/name,output/name)
    (output/"phrase-model.json").write_text(json.dumps(model,ensure_ascii=False,separators=(",",":")))
    print(len(tags),len(masks),audit_bank(output,read_voice(output),EXCLUDED))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus","bank","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--cost",type=float,default=8.)
    args = cli.parse_args()
    build(args.corpus,args.bank,args.output,args.cost)
