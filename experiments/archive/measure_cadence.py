#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare the pitch fall between matched phrase openings and endings."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.evaluation.compare_book import audio, slice_audio, spectral_measure
from experiments.archive.speech import WORD
from inference.frontend.lexicon import phrase_parts


def spans(text,model):
    index = 0
    parts = phrase_parts(text,model.get("linked_commas",()),model.get("trailing_commas",()))
    for j,part in enumerate(parts):
        words = WORD.findall(part)
        if len(words)>=4:
            mark = parts[j+1] if j+1<len(parts) else "."
            yield index,words,mark
        index += len(words)


def contours(folder,variant,model):
    with (folder/"result/words.csv").open() as stream:
        rows = {(r["case"],int(r["index"])):r for r in csv.DictReader(stream)
                if r["variant"]==variant}
    data = {}
    for path in (folder/"synth/cori").glob(f"*--{variant}.lab"):
        case = path.name.split("--")[0]
        takes = [audio(folder/"clips"/(case+"--"+name+".wav")) for name in ("original",variant)]
        for start,words,mark in spans(path.read_text(),model):
            points = []
            for i in (0,1,len(words)-2,len(words)-1):
                r = rows.get((case,start+i))
                if not r:
                    break
                if r["word"]!=words[i]:
                    raise ValueError("Expected matching phrase words")
                point = []
                for signal,key in zip(takes,("original","generated"),strict=True):
                    clip = slice_audio(signal,float(r[key+"_start"]),float(r[key+"_end"]))
                    _,pitch = spectral_measure(clip)
                    if np.isfinite(pitch).sum()<3:
                        break
                    point.append(np.nanmedian(pitch))
                if len(point)!=2:
                    break
                points.append(point)
            if len(points)==4:
                values = 1200*np.log2(np.asarray(points)/214)
                data[case,start,tuple(words),mark] = values[:2].mean(axis=0)-values[2:].mean(axis=0)
    return data


def report(studies):
    shared = sorted(set.intersection(*(set(data) for data in studies)))
    if not shared:
        raise ValueError("No comparable phrases with four voiced anchors")
    reference = np.array([studies[0][k][0] for k in shared])
    for study in studies:
        ref,gen = np.asarray([study[k] for k in shared]).T
        if not np.array_equal(ref,reference):
            raise ValueError("Reference pitch differs")
        yield dict(count=len(ref),reference_fall=round(float(np.median(ref)),2),
                   generated_fall=round(float(np.median(gen)),2),
                   mean_abs_error=round(float(abs(gen-ref).mean()),2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry",nargs=3,action="append",required=True,metavar=("RUN","VARIANT","BANK"))
    args = parser.parse_args()
    studies = [contours(Path(run),label,json.loads((Path(bank)/"phrase-model.json").read_bytes()))
               for run,label,bank in args.entry]
    for (_,_,bank),result in zip(args.entry,report(studies),strict=True):
        print(bank,json.dumps(result))
