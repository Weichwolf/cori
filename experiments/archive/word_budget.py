#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare target, source plan and aligned output duration on a common reference."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from experiments.archive.measure_phrase_register import readings
from experiments.archive.splice_reference import vowels
from experiments.archive.word_clock import intervals


def summarize(rows):
    if not rows:
        return dict(words=0,bias_ms=None,mae_ms=None,p90_ms=None,ratio=None)
    reference,goal,plan,actual = np.asarray(rows).T
    errors = np.stack([goal,plan,actual])-reference
    return dict(words=len(rows),bias_ms=errors.mean(1).round(2).tolist(),
                mae_ms=abs(errors).mean(1).round(2).tolist(),
                p90_ms=round(float(np.percentile(abs(errors[-1]),90)),2),
                ratio=round(float(actual.sum()/reference.sum()),4))


def groups_for(rows,counts):
    return dict(all_words=summarize(list(rows.values())),
                multiple=summarize([r for key,r in rows.items() if counts[key]>=2]))


def compare(runs):
    if len({r.name for r in runs})!=len(runs):
        raise ValueError("Expected distinct run names")
    aligned = [readings(run/"audit") for run in runs]
    ref = aligned[0]
    if any(r.keys()!=ref.keys() for r in aligned):
        raise ValueError("Expected identical aligned words")
    groups = {}
    for case in sorted(set(k for k,_ in ref)):
        grid = runs[0]/"audit/grids"/(case+"--original.TextGrid")
        counts = Counter((i,w) for (i,w,_,_),_ in vowels(grid))
        for c,i in ref:
            if c==case:
                groups[c,i] = counts[i,ref[c,i]["word"]]
    output = {}
    for run,data in zip(runs,aligned,strict=True):
        rows = {}
        for plan in sorted(run.glob("*.plan.json")):
            case = plan.name.split(".")[0]
            score = json.loads(plan.read_bytes())
            words = [w for c in score["clauses"] for w in c["words"]]
            for i,(word,(a,b,g)) in enumerate(zip(words,intervals(score["events"]),strict=True)):
                orig,r = ref[case,i],data[case,i]
                if orig["word"]!=r["word"] or r["word"]!=word:
                    raise ValueError(f"Word mismatch in {case} at {i}")
                rows[case,i] = [1000*(float(orig["original_end"])-float(orig["original_start"])),
                                g*1000/RATE,(b-a)*1000/RATE,
                                1000*(float(r["generated_end"])-float(r["generated_start"]))]
        if rows.keys()!=ref.keys():
            raise ValueError("Incomplete plan")
        output[run.name] = groups_for(rows,groups)
    return output


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",nargs="+",type=Path)
    print(json.dumps(compare(cli.parse_args().run),indent=2))
