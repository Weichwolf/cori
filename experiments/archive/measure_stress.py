#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare predicted and performed duration by lexical stress on aligned vowels."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from inference.frontend.text import VOWELS, WORD, phone
from training.corpus.alignment_io import read_tier
from inference.frontend.lexical_stress import load
from experiments.archive.measure_vowel_timing import aligned
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, Voice, prepare_lexicon, read_voice


def aligned_spans(path):
    vowels = [(label,a,b) for a,b,p in read_tier(path,"phones")
              if (label:=phone(p)) and label[0] in VOWELS]
    for start,stop,word in read_tier(path,"words"):
        if WORD.fullmatch(word):
            yield word, [(label,a,b) for label,a,b in vowels if start <= (a+b)/2 < stop]


def rows(folder, directory, variant, dictionary, g2p, final=False):
    stress = load(dictionary)
    bank = read_voice(directory)
    labs = sorted((folder/"synth/cori").glob(f"*--{variant}.lab"))
    if not labs:
        raise ValueError("Missing synthesis labels")
    lexicon = prepare_lexicon("\n".join(p.read_text() for p in labs),
                              directory/"pronunciation.dict", g2p)
    voice = Voice(bank, lexicon)
    for lab in labs:
        case = lab.stem.split("--")[0]
        source = aligned(folder/"grids"/f"{case}--original.TextGrid")
        played = aligned_spans(folder/"grids"/f"{lab.stem}.TextGrid")
        plan = []

        def observe(words, index, phones, mark, durations):
            targets = [(p, t*1000/RATE) for p,t in zip(phones,durations,strict=True) if p[0] in VOWELS]
            plan.append((words[index], targets))

        if final:
            voice.plan(lab.read_text(), observe_target=observe)
        else:
            voice.plan(lab.read_text(), observe_pace=observe)
        path = folder/"midi"/(lab.stem+".mid")
        score = performance(path if path.exists() else folder/(case+".mid"), bank, PRELUDE)
        gates = [e for e in score["events"] if "gate" in e]
        for (word, goals),(ref, left),(syn, right) in zip(plan,source,played,strict=True):
            if word != ref or word != syn:
                raise ValueError(f"Word mismatch in {case}")
            if len(left) != len(right) or len(left) != len(goals):
                continue
            primary = stress.get((word,len(left)))
            for i,((label,target),(p,original),(q,start,stop)) in enumerate(zip(goals,left,right,strict=True)):
                if label != p or label != q:
                    continue
                kind = ("single" if len(left)==1 else "unknown" if primary is None else
                        "primary" if primary==i else "other")
                a,b = start*RATE,stop*RATE
                actual = round((stop-start)*1000)
                gate_ms = sum(max(0,min(b,e["at"]+e["gate"])-max(a,e["at"])) for e in gates)*1000/RATE
                yield case,word,label,kind,original,target,actual,gate_ms


def report(data):
    groups = defaultdict(list)
    for _,_,_,kind,*values in data:
        groups[kind].append(values)
        groups[kind+("_held" if values[-1] else "_plain")].append(values)
    result = {}
    for kind, values in groups.items():
        source, predicted, actual, gate = np.asarray(values).T
        result[kind] = dict(count=len(source), sustained=int(sum(gate>0)),
                            means_ms=np.mean(values,axis=0).round(2).tolist(),
                            mae_ms=np.mean(abs(np.stack([predicted,actual])-source),axis=1).round(2).tolist())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("variant")
    parser.add_argument("dictionary", type=Path)
    parser.add_argument("--g2p")
    parser.add_argument("--final", action="store_true", help="Use the final text planner targets")
    args = parser.parse_args()
    print(json.dumps(report(rows(**vars(args))),indent=2))
