#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Separate text planning error from rendered word duration error."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.archive.intonation import PHASE_ONE, wheel_phase
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, RATE, Voice, prepare_lexicon, read_voice


def planned_words(voice,text,focus=None):
    targets = []

    def record(words,i,phones,mark,durations):
        targets.append((words[i],sum(durations)*1000/RATE,i==len(words)-1))
        if focus is not None:
            from inference.frontend.text import VOWELS
            from experiments.archive.focus_duration import WEAK, isolated
            category = ("function" if words[i] in WEAK else
                        "mono" if sum(p[0] in VOWELS for p in phones)==1 else "poly")
            focus.append((category, isolated(words, i)))

    voice.plan(text,observe_target=record)
    return targets


def errors(rows,plans):
    for row in rows:
        word,planned,final = plans[row["case"]][int(row["index"])]
        if word!=row["word"]:
            raise ValueError(f"Word index mismatch for {row['case']} at {row['index']}")
        reference = 1000*(float(row["original_end"])-float(row["original_start"]))
        generated = 1000*(float(row["generated_end"])-float(row["generated_start"]))
        yield final,planned-reference,generated-planned,generated-reference


def focus_groups(rows, plans, labels):
    """Compare target and rendered timing by lexical neighbourhood."""
    groups = {}
    for row, delta in zip(rows, errors(rows, plans), strict=True):
        category, alone = labels[row["case"]][int(row["index"])]
        name = category if category=="function" else category+("_isolated" if alone else "_adjacent")
        groups.setdefault(name, []).append(delta)
    return {name: summarize(items) for name, items in sorted(groups.items())}


def duration_groups(rows,plans):
    """Stratify by the text prediction before MIDI sustain compensation."""
    groups = {}
    for row,delta in zip(rows,errors(rows,plans),strict=True):
        _,ms,final = plans[row["case"]][int(row["index"])]
        key = "final" if final else "short" if ms<200 else "medium" if ms<500 else "long"
        groups.setdefault(key,[]).append(delta)
    return {key:summarize(values)["all"] for key,values in groups.items()}


def wheel_delta(phase,start,stop):
    """Compare elapsed frames with the equivalent full-rate source interval."""
    first,last = round(start*RATE),round(stop*RATE)
    if not 0<=first<last<len(phase):
        raise ValueError("Word interval outside the MIDI performance")
    return (last-first-(phase[last]-phase[first])/PHASE_ONE)*1000/RATE


def bend_report(bank,folder,variant,rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["case"],[]).append(row)
    changes = []
    for case,group in groups.items():
        path = folder/"midi"/f"{case}--{variant}.mid"
        if not path.exists():
            path = folder/f"{case}.mid"
        phase = wheel_phase(performance(path,bank,PRELUDE))
        for row in group:
            delta = wheel_delta(phase,float(row["generated_start"]),float(row["generated_end"]))
            changes.append((delta,float(row["duration_difference_ms"])))
    if not changes:
        raise ValueError("Missing aligned words")
    delta,error = np.asarray(changes).T
    return dict(words=len(delta),median_abs_ms=round(float(np.median(abs(delta))),2),
                p90_abs_ms=round(float(np.percentile(abs(delta),90)),2),
                max_abs_ms=round(float(abs(delta).max()),2),
                mean_abs_render_error_ms=round(float(abs(error).mean()),2),
                mean_abs_neutral_error_ms=round(float(abs(error-delta).mean()),2))


def register_report(texts,model,rows):
    """Group timing errors by text prediction, independent of measured pitch."""
    from experiments.archive.measure_register import plan
    from experiments.archive.phrase_pitch import CENTER_HZ

    targets = {case:list(plan(text,model)) for case,text in texts.items()}
    groups = {"above_centre":[],"at_or_below_centre":[]}
    for row in rows:
        word,hz,_ = targets[row["case"]][int(row["index"])]
        if word!=row["word"]:
            raise ValueError("Word mismatch in timing report")
        key = "above_centre" if hz>CENTER_HZ else "at_or_below_centre"
        groups[key].append(float(row["duration_difference_ms"]))
    return {key:dict(words=len(values),bias_ms=round(float(np.mean(values)),2),
                     mean_abs_ms=round(float(np.mean(np.abs(values))),2),
                     p90_abs_ms=round(float(np.percentile(np.abs(values),90)),2))
            for key,values in groups.items() if values}


def punctuation_report(texts,model,rows):
    """Compare internal pauses using only marks retained by the phrase splitter."""
    from collections import defaultdict
    from experiments.archive.speech import WORD
    from inference.frontend.lexicon import phrase_parts

    labels = {}
    for case,text in texts.items():
        parts = phrase_parts(text,model.get("linked_commas",()),model.get("trailing_commas",()))
        tokens = []
        for j,part in enumerate(parts):
            for i,word in enumerate(WORD.findall(part)):
                mark = parts[j-1] if i==0 and j else ""
                labels[case,len(tokens)] = word,mark
                tokens.append(word)
    groups = defaultdict(list)
    for row in rows:
        word,mark = labels[row["case"],int(row["index"])]
        if word!=row["word"]:
            raise ValueError("Pause report text differs from alignment")
        if mark and row["gap_difference_ms"]!="":
            groups[mark].append(float(row["gap_difference_ms"]))
    if groups:
        groups["all"] = [v for group in groups.values() for v in group]
    return {key:dict(count=len(values),bias_ms=round(float(np.mean(values)),2),
                     mean_abs_ms=round(float(np.mean(np.abs(values))),2),
                     median_abs_ms=round(float(np.median(np.abs(values))),2))
            for key,values in groups.items()}


def passage_timing(rows):
    """Separate accumulated speech and gap drift on adjacent matched words."""
    adjacent = [row for row in rows if row["gap_difference_ms"]!=""]
    missed = [row for row in adjacent if float(row["reference_gap_ms"])>=120
              and float(row["generated_gap_ms"])<=35]
    return dict(words=len(rows),adjacent=len(adjacent),
                total_word_delta_ms=sum(float(row["duration_difference_ms"]) for row in rows),
                total_gap_delta_ms=sum(float(row["gap_difference_ms"]) for row in adjacent),
                median_abs_onset_ms=float(np.median([abs(float(row["onset_difference_ms"]))
                                                    for row in rows])),
                missed_long_gaps=len(missed),
                missed_gap_delta_ms=sum(float(row["gap_difference_ms"]) for row in missed))


def summarize(rows):
    result = {}
    for name,flag in (("all",None),("final",True),("other",False)):
        data = [r[1:] for r in rows if flag is None or r[0]==flag]
        if not data:
            continue
        group = {"words":len(data)}
        for label,values in zip(("plan_minus_reference","render_minus_plan","render_minus_reference"),
                                np.array(data).T,strict=True):
            absolute = abs(values)
            group[label] = dict(bias_ms=round(float(values.mean()),2),
                                median_abs_ms=round(float(np.median(absolute)),2),
                                mean_abs_ms=round(float(absolute.mean()),2),
                                p90_abs_ms=round(float(np.percentile(absolute,90)),2))
        result[name] = group
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank",type=Path)
    parser.add_argument("run",type=Path)
    parser.add_argument("variant")
    parser.add_argument("--g2p",default="english_uk_mfa")
    args = parser.parse_args()
    suffix = "--"+args.variant+".lab"
    texts = {p.name.removesuffix(suffix):p.read_text()
             for p in (args.run/"synth/cori").glob("*"+suffix)}
    if not texts:
        parser.error("No text inputs for that variant")
    lexicon = prepare_lexicon("\n".join(texts.values()),args.bank/"pronunciation.dict",args.g2p)
    voice = Voice(read_voice(args.bank),lexicon)
    labels = {key:[] for key in texts}
    plans = {key:planned_words(voice,text,labels[key]) for key,text in texts.items()}
    with (args.run/"result/words.csv").open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["variant"]==args.variant]
    if {r["case"] for r in rows}!=plans.keys():
        parser.error("Expected matching text and evaluation cases")
    report = summarize(list(errors(rows,plans)))
    report["duration_groups"] = duration_groups(rows,plans)
    report["focus_groups"] = focus_groups(rows,plans,labels)
    report["passages"] = passage_timing(rows)
    if voice.bank.get("bend_range"):
        report["wheel"] = bend_report(voice.bank,args.run,args.variant,rows)
    if voice.bank.get("phrase_model"):
        report["punctuation"] = punctuation_report(texts,voice.bank["phrase_model"],rows)
        report["register"] = register_report(texts,voice.bank["phrase_model"],rows)
    print(json.dumps(report,indent=2))
