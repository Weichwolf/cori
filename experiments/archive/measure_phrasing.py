#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare all aligned gaps and relative word arrivals using one fixed reference."""

import argparse
from pathlib import Path

import numpy as np

from inference.frontend.text import WORD
from experiments.archive.measure_phrase_register import readings
from inference.frontend.lexicon import phrase_parts


def positions(text):
    labels,marks = [],{}
    for part in phrase_parts(text):
        words = WORD.findall(part)
        if words:
            labels.extend(words)
        elif part.strip() and labels:
            marks[len(labels)] = part.strip()
    return labels,marks


def compare(runs):
    data = [readings(run/"audit") for run in runs]
    if not data[0] or any(d.keys()!=data[0].keys() for d in data[1:]):
        raise ValueError("Expected identical aligned cases")
    gaps,arrivals,groups = [],[],[]
    for case in sorted({k[0] for k in data[0]}):
        texts = [(r/"synth/cori"/(case+"--python.lab")).read_text() for r in runs]
        if len(set(texts))!=1:
            raise ValueError("Expected identical text inputs")
        labels,marks = positions(texts[0])
        origin = None
        for i,word in enumerate(labels):
            rows = [d[case,i] for d in data]
            if any(r["word"]!=word for r in rows):
                raise ValueError("Expected identical word sequences")
            start = 1000*np.array([float(rows[0]["original_start"]),
                                   *(float(r["generated_start"]) for r in rows)])
            if origin is None:
                origin = start
                continue
            arrivals.append(start-origin)
            gaps.append([float(rows[0]["reference_gap_ms"]),
                         *(float(r["generated_gap_ms"]) for r in rows)])
            groups.append(marks.get(i,""))
    if len(arrivals)+len({k[0] for k in data[0]})!=len(data[0]):
        raise ValueError("Incomplete gap comparison")
    delta = np.array(arrivals)
    print("Runs",*[r.name for r in runs])
    print("Arrival MAE ms",abs(delta[:,1:]-delta[:,:1]).mean(0).round(1))
    rows = np.array(gaps)
    for name,mask in (("all",np.ones(len(rows),bool)),("comma",np.array(groups)==","),
                      ("unmarked",np.array(groups)=="")):
        if mask.any():
            x = rows[mask]
            ref,syn = x[:,:1],x[:,1:]
            print(name,len(x),"MAE ms",abs(syn-ref).mean(0).round(2),
                  "new",((ref<=35)&(syn>35)).sum(0),
                  "missed",((ref>=120)&(syn<=35)).sum(0),
                  "net ms",(syn-ref).sum(0).astype(int))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs",type=Path,nargs="+")
    compare(cli.parse_args().runs)
