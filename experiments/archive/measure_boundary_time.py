#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure pre-comma words and following pauses with shared reference timing."""

import argparse
import json
from pathlib import Path

import numpy as np

from inference.frontend.text import WORD
from experiments.archive.measure_reach import fixed_reference
from inference.frontend.lexicon import phrase_parts


def boundaries(text,model):
    parts = phrase_parts(text,model.get("linked_commas",()),model.get("trailing_commas",()))
    labels = []
    cuts = []
    for part in parts:
        if part=="," and labels:
            cuts.append(len(labels))
        labels.extend(WORD.findall(part))
    return labels,[k for k in cuts if k<len(labels)]


def metrics(left,right):
    word = left["duration_difference_ms"]
    gap = right["gap_difference_ms"]
    if gap is None:
        raise ValueError("Missing aligned pause")
    return [word,abs(word),abs(gap),abs(word+gap),abs(right["onset_difference_ms"])]


def repeat_time(bank,run,cases):
    """Check planned source limits and measure actual repeated time before release."""
    from experiments.archive.bank import RATE
    from experiments.archive.intonation import PHASE_ONE, wheel_phase
    from experiments.archive.midi_speech import performance
    from experiments.archive.speech import PRELUDE

    capped = []
    milliseconds = 1000/RATE
    for case in sorted(cases):
        plan = json.loads((run/(case+".plan.json")).read_bytes())
        if not any("max_gate" in event for event in plan["events"]):
            continue
        score = performance(run/(case+".mid"),bank,PRELUDE)
        phase = wheel_phase(score)
        for event,note in zip(plan["events"],score["events"],strict=True):
            if "max_gate" not in event:
                continue
            if event["gate"]>event["max_gate"] or event["file"]!=note["file"]:
                raise ValueError("Gate budget exceeded or note ordering changed")
            at = note["at"]
            end = at+note["gate"]
            source = (phase[end]-phase[at])/PHASE_ONE
            elapsed = np.searchsorted(phase[at:end]-phase[at],note["loop"][1]*PHASE_ONE)
            capped.append([source-event["max_gate"],note["gate"]-elapsed])
    if capped:
        drift,repeat = np.asarray(capped).T*milliseconds
        print(run.name,len(capped),"capped gates, max source overrun and replay repeat ms",
              round(float(max(0,drift.max())),2),round(float(repeat.max()),2),
              "total repeated ms",round(float(repeat.sum()),2))


def compare(bank,runs):
    model = json.loads((bank/"phrase-model.json").read_bytes())
    names = {p.stem for p in runs[0].glob("*.mid")}
    if not names or any(names!={p.stem for p in run.glob("*.mid")} for run in runs):
        raise ValueError("Expected matching MIDI cases")
    patch = json.loads((bank/'bank.json').read_bytes())
    for run in runs:
        repeat_time(patch,run,names)
    data = fixed_reference(runs,names)
    keys = []
    for case in sorted(names):
        text = (runs[0]/"synth/cori"/(case+"--python.lab")).read_text()
        labels,cuts = boundaries(text,model)
        for run,records in zip(runs,data,strict=True):
            path = run/"synth/cori"/(case+"--python.lab")
            if path.read_text()!=text or any(records[case,i]["word"]!=w for i,w in enumerate(labels)):
                raise ValueError("Expected identical text and word labels")
        keys.extend((case,k) for k in cuts)
    if not keys:
        raise ValueError("No internal commas")
    passages,index = np.unique([case for case,k in keys],return_inverse=True)
    draws = np.random.default_rng(127).integers(len(passages),size=(5000,len(passages)))
    counts = np.bincount(index)[draws].sum(1)
    print(len(keys),"commas in",len(passages),"passages")
    print("Mean signed word error, absolute word, gap, combined and next onset errors in ms")
    for i,(run,records) in enumerate(zip(runs,data,strict=True)):
        rows = np.array([metrics(records[case,k-1],records[case,k]) for case,k in keys])
        if not i:
            original = rows
        delta = rows[:,1]-original[:,1]
        bootstrap = np.bincount(index,weights=delta)[draws].sum(1)/counts
        print(run.name,rows.mean(0).round(2),"improved / worse",sum(delta<-.1),sum(delta>.1),
              "word MAE change interval",np.percentile(bootstrap,[2.5,97.5]).round(2))
        for j in (delta.argmin(),delta.argmax()):
            case,k = keys[j]
            print(case,records[case,k-1]["word"],"absolute error change",round(delta[j],1))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank",type=Path)
    cli.add_argument("runs",type=Path,nargs="+")
    args = cli.parse_args()
    compare(args.bank,args.runs)
