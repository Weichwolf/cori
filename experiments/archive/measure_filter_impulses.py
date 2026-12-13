#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Separate BP12 response from the scheduling cost of its CC53 messages."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.archive.bank import CHANNEL, RATE
from experiments.archive.breath import apply_control
from experiments.evaluation.compare_book import audio, comparison_audio, impulses, words
from experiments.archive.intonation import mix_bent
from experiments.archive.midi_speech import performance, read_tracks
from experiments.archive.speech import PRELUDE, pcm_file, read_voice
from experiments.archive.speech_filter import parallel


def peaks(pcm, reference, ref_words, gen_words):
    signal = np.rint(pcm*(32767*10**(-1/20)/max(1,np.max(abs(pcm)))))/32768
    _, normalized, _ = comparison_audio(reference,signal,ref_words,gen_words)
    return [round(p["time_seconds"]*RATE) for p in impulses(normalized)
            if not p["repeats_at_voice_period"]]


def compare(directory, baseline, trial):
    bank = read_voice(directory)

    @lru_cache(maxsize=512)
    def load(path):
        return pcm_file(directory,path,raw=True)

    totals = np.zeros((2,2),dtype=int)
    moved = messages = edits = 0
    added = removed = ramp = shifted = unchanged = 0
    paths = sorted((trial/"midi").glob("*.mid"))
    if not paths:
        raise ValueError("Expected development MIDI files")
    for path in paths:
        case = path.stem.split("--")[0]
        if not case.startswith("06-"):
            raise ValueError("Use development only")
        previous, = (baseline/"midi").glob(case+"--*.mid")
        division, original = read_tracks(previous, allow_pitch_wheel=True)
        resolution, events = read_tracks(path, allow_pitch_wheel=True)
        body = [e for e in events if e[1:3] != (0xb0 | CHANNEL, 53)]
        if resolution != division or [e[1:] for e in original] != [e[1:] for e in body]:
            raise ValueError("Expected identical performance data apart from balance")
        moved += sum(x[0] != y[0] for x,y in zip(original,body,strict=True))
        messages += len(body)
        edits += len(events)-len(body)
        dry = performance(previous,bank,PRELUDE)
        wet = performance(path,bank,PRELUDE)
        if dry.get("balance") or wet.get("filter_changes"):
            raise ValueError("Expected dry and fixed BP12 renders")
        reference = audio(trial/"clips"/(case+"--original.wav"))
        ref_words = words(trial/"grids"/(case+"--original.TextGrid"))
        gen_words = words(baseline/"grids"/(previous.stem+".TextGrid"))
        changes = wet["balance"]
        flags = {}
        for i,score in enumerate((dry,wet)):
            raw = mix_bent(dict(score,balance=[],breath=[]),load)
            for j,x in enumerate((raw,parallel(raw,changes,bank["parallel_bp12"]))):
                if score.get("breath"):
                    x = apply_control(x,score["breath"])
                if i==j:
                    folder,stem = (trial,path.stem) if i else (baseline,previous.stem)
                    actual = audio(folder/"clips"/(stem+".wav"))
                    if not np.array_equal(actual*32768,np.rint(x*(32767*10**(-1/20)/np.max(abs(x))))):
                        raise ValueError("MIDI replay differs from WAV")
                flags[i,j] = peaks(x,reference,ref_words,gen_words)
                totals[i,j] += len(flags[i,j])
        def near(t,key):
            return any(abs(t-k)<=round(.002*RATE) for k in flags[key])
        removed += sum(not near(t,(1,1)) for t in flags[0,0])
        for t in flags[1,1]:
            if near(t,(0,0)):
                continue
            added += 1
            ramp += any(0<=t-k<=round(.005*RATE) for k,_ in changes)
            shifted += near(t,(1,0))
            unchanged += near(t,(0,1))
    return dict(messages=messages,moved=moved,edits=edits,
                dry_clock=totals[0].tolist(),cc_clock=totals[1].tolist(),
                added=added,removed=removed,during_ramp=ramp,
                also_with_rescheduled_dry=shifted,also_with_original_clock_wet=unchanged)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank","baseline","trial"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    print(compare(args.bank,args.baseline,args.trial))
