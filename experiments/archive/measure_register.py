#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare predicted word pitch, playback and reference on common voiced words."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.archive.phrase_pitch import CENTER_HZ, examples, predict
from experiments.archive.midi_speech import read_tracks
from experiments.archive.speech import PRELUDE


def plan(text,model):
    terms = examples(text,model.get("linked_commas",()),model.get("trailing_commas",()))
    for (word,features),(spoken,hz) in zip(terms,predict(text,model),strict=True):
        if word!=spoken:
            raise ValueError("Prediction and phrasing disagree")
        yield word, CENTER_HZ*(hz/CENTER_HZ)**model.get("pitch_span",1), "right0" in features


def summarize(passages):
    """Centre the three pitch tracks independently within each passage."""
    centered = []
    last = []
    for rows in passages:
        if len(rows)<2:
            continue
        values = np.asarray(rows)
        cents = 1200*np.log2(values[:,:3]/CENTER_HZ)
        centered.append(cents-cents.mean(axis=0))
        last.extend(cents[values[:,3].astype(bool)])
    if not centered:
        raise ValueError("No passages with multiple voiced words")
    pooled = np.vstack(centered)
    names = ("text","midi","recording")
    summary = dict(words=len(pooled),passages=len(centered),final_words=len(last))
    summary["spread_cents"] = dict(zip(names,np.round(pooled.std(axis=0),2).tolist()))
    if last:
        summary["median_final_cents"] = dict(zip(names,np.round(np.median(last,axis=0),2).tolist()))
    for i,j in ((0,1),(0,2),(1,2)):
        x,y = pooled[:,i],pooled[:,j]
        scale = np.linalg.norm(x)*np.linalg.norm(y)
        summary[names[i]+"_"+names[j]+"_correlation"] = round(float(x@y/scale),4) if scale else None
    return summary


def limit_time(events,division):
    """Integrate time at the wheel limits including spans with no new message."""
    limit = ticks = previous = 0
    for tick,command,a,b in events:
        if limit:
            ticks += tick-previous
        if command&240==224:
            limit = abs(a+(b<<7)-8192)>=8191
        previous = tick
    return ticks/(2*division),max(0.,previous/(2*division)-PRELUDE)


def measure(folder,variant,model):
    labels = {p.name.split("--")[0]:list(plan(p.read_text(),model))
              for p in (folder/"synth/cori").glob("*--"+variant+".lab")}
    groups = {case:[] for case in labels}
    with (folder/"result/words.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["variant"]!=variant:
                continue
            word,hz,final = labels[row["case"]][int(row["index"])]
            if row["word"]!=word:
                raise ValueError(f"Alignment mismatch in {row['case']} at {row['index']}")
            if row["original_pitch_hz"] and row["generated_pitch_hz"]:
                groups[row["case"]].append(
                    (hz,float(row["generated_pitch_hz"]),float(row["original_pitch_hz"]),final))
    report = summarize(groups.values())
    total = limited = 0.
    for case in groups:
        path = folder/"midi"/f"{case}--{variant}.mid"
        if not path.exists():
            path = folder/f"{case}.mid"
        division,events = read_tracks(path,allow_pitch_wheel=True)
        seconds,duration = limit_time(events,division)
        limited += seconds
        total += duration
    report.update(limit_seconds=round(limited,3),duration_seconds=round(total,3),
                  limit_fraction=round(limited/total,4) if total else None)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank",type=Path)
    parser.add_argument("folder",type=Path)
    parser.add_argument("variant")
    args = parser.parse_args()
    model = json.loads((args.bank/"phrase-model.json").read_bytes())
    print(json.dumps(measure(args.folder,args.variant,model),indent=2))
