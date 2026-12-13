#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare changed MIDI passages and their word pitch against one reference alignment."""

import argparse
from pathlib import Path

import numpy as np


def paired(data):
    if not data or not data[0] or any(set(d)!=set(data[0]) for d in data):
        raise ValueError("Expected matching word indices")
    result = []
    for key in sorted(data[0]):
        rows = [d[key] for d in data]
        if any(r["word"]!=rows[0]["word"] for r in rows):
            raise ValueError("Inconsistent word labels")
        pitch = [rows[0]["original_pitch_hz"],*(r["generated_pitch_hz"] for r in rows)]
        if all(pitch):
            ref,*played = map(float,pitch)
            error = abs(1200*np.log2(np.array(played)/ref))
            result.append((key,rows[0]["word"],error))
    if not result:
        raise ValueError("No common voiced words")
    return result


def fixed_reference(runs,cases):
    """Reuse one reference grid and one generated grid per distinct waveform."""
    from hashlib import sha256
    from experiments.evaluation.compare_book import audio, compare_words, comparison_audio, summarize, words

    data = [{} for run in runs]
    errors = [[] for run in runs]
    expected = voiced = 0
    for case in sorted(cases):
        original = Path("clips")/(case+"--original.wav")
        rendered = Path("clips")/(case+"--python.wav")
        grids = Path("audit/grids")
        reference = audio(runs[0]/original)
        original_bytes = (runs[0]/original).read_bytes()
        ref_words = words(runs[0]/grids/(original.stem+".TextGrid"))
        expected += len(ref_words)
        cache = {}
        for i,run in enumerate(runs):
            if (run/original).read_bytes()!=original_bytes:
                raise ValueError("Reference audio differs")
            digest = sha256((run/rendered).read_bytes()).digest()
            if digest not in cache:
                signal = audio(run/rendered)
                marks = words(run/grids/(rendered.stem+".TextGrid"))
                _,_,db = comparison_audio(reference,signal,ref_words,marks)
                cache[digest] = compare_words(reference,signal,ref_words,marks,case,"python",db)
            rows,delta,count = cache[digest]
            if not i:
                voiced += count
            data[i].update({(case,r["index"]):r for r in rows})
            errors[i].extend(delta)
    for run,records,pitches in zip(runs,data,errors,strict=True):
        summary = summarize(list(records.values()),expected,pitches,voiced)
        print(run.name,"matched",summary["matched_words"],"median mel, pitch, duration, p90 duration, coverage",
              *(summary[k] for k in ("median_mel_spectral_distance_db","median_voiced_pitch_error_cents",
                                     "median_absolute_word_duration_error_ms","p90_absolute_word_duration_error_ms",
                                     "voiced_coverage")))
    return data


def compare(runs):
    scores = [{p.stem:p for p in run.glob("*.mid")} for run in runs]
    names = sorted(scores[0])
    if not names or any(sorted(s)!=names for s in scores):
        raise ValueError("Expected matching MIDI passages")
    rows = paired(fixed_reference(runs,names))
    for i,run in enumerate(runs):
        changed = [k for k in names if scores[0][k].read_bytes()!=scores[i][k].read_bytes()]
        errors = np.array([x[i] for _,_,x in rows])
        delta = [(round(float(x[i]-x[0]),1),case,j,w) for (case,j),w,x in rows if case in changed]
        print(run.name,"changed MIDI",len(changed),"voiced words",len(errors),
              "mean cents",round(float(errors.mean()),2),"p90",round(float(np.percentile(errors,90)),2),
              "over 400",sum(errors>400))
        if delta:
            print("Largest reduction",min(delta),"largest increase",max(delta))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs",nargs="+",type=Path)
    compare(cli.parse_args().runs)
