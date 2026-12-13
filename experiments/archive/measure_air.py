#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure audible energy in aligned punctuation gaps without labelling breaths."""

import argparse
import csv
from difflib import SequenceMatcher
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from inference.frontend.text import WORD
from training.corpus.alignment_io import read_tier
from experiments.evaluation.compare_book import audio
from experiments.archive.phone_envelope import RESERVED
from inference.frontend.lexicon import phrase_parts

STEP = RATE//100


def levels(signal):
    frames = signal[:len(signal)//STEP*STEP].reshape(-1, STEP).astype(float)
    return 10*np.log10(np.maximum(1e-15, np.var(frames, axis=1)))


def profile(db, start, stop):
    # Leave 50 ms on each side for alignment error and final consonants.
    a, b = round(start*100)+5, round(stop*100)-5
    if b-a < 14:
        return None
    if a < 0 or b > len(db):
        raise ValueError("Pause outside recording")
    gap = np.maximum(-60., db[a:b])
    envelope = [np.percentile(region, 75) for region in np.array_split(gap, 5)]
    return [round(float(v), 2) for v in (np.percentile(gap, 90), *envelope)]


def boundaries(text, model):
    words = []
    marks = {}
    parts = phrase_parts(text, model.get("linked_commas", ()), model.get("trailing_commas", ()))
    for i, part in enumerate(parts):
        clause = WORD.findall(part)
        words.extend(clause)
        if clause and i+1 < len(parts):
            marks[len(words)-1] = (parts[i+1][-1], len(clause))
    return words, marks


def observations(text, model, grid, signal):
    db = levels(signal)
    db -= np.percentile(db, 80)
    tokens, marks = boundaries(text, model)
    aligned = [(a,b,w) for a,b,w in read_tier(grid, "words") if WORD.fullmatch(w)]
    match = SequenceMatcher(None, [w for _,_,w in aligned], tokens, autojunk=False)
    for i,j,n in match.get_matching_blocks():
        for k in range(n-1):
            if j+k not in marks:
                continue
            start, stop = aligned[i+k][1], aligned[i+k+1][0]
            yield j+k, *marks[j+k], round(1000*(stop-start)), profile(db, start, stop)


def inventory(root, model):
    clips = json.loads((root/"clips.json").read_bytes())
    if not clips or any(c["role"] != "inventory" or c["track"] in RESERVED for c in clips):
        raise ValueError("Expected inventory chapters only")
    current = None
    for clip in clips:
        track = clip["track"]
        if track >= 100:
            continue
        if current != track:
            rate, pcm = wavfile.read(root/"decoded"/f"{track:02}.wav", mmap=True)
            if rate != RATE or pcm.ndim != 1:
                raise ValueError("Expected mono inventory at speech rate")
            current = track
        start = round(clip["offset_seconds"]*RATE)
        signal = pcm[start:start+round(clip["duration"]*RATE)]
        grid = root/"textgrids"/(clip["id"]+".TextGrid")
        for row in observations(clip["text"], model, grid, signal):
            yield clip["id"], *row


def paired(root, model, label):
    for lab in sorted((root/"synth/cori").glob("*--"+label+".lab")):
        case = lab.stem.split("--")[0]
        def read(name):
            grid = root/"grids"/f"{case}--{name}.TextGrid"
            signal = audio(root/"clips"/f"{case}--{name}.wav")
            return {i: rest for i,*rest in observations(lab.read_text(), model, grid, signal)}
        original, generated = read("original"), read(label)
        for i in sorted(original.keys() & generated.keys()):
            mark, count, gap, ref = original[i]
            yield case, i, mark, count, gap, ref, *generated[i][2:]


def audit_rests(root, source, variant):
    """Measure MIDI clearance on both sides of isolated breath samples."""
    from experiments.archive.speech import PRELUDE, performance, read_voice

    bank = read_voice(source)
    files = {u["file"] for u in bank["units"] if u.get("inhale")}
    clearance = []
    for lab in sorted((root/"synth/cori").glob("*--"+variant+".lab")):
        midi = root/"midi"/(lab.stem+".mid")
        if not midi.exists():
            midi = root/(lab.stem.split("--")[0]+".mid")
        notes = performance(midi, bank, PRELUDE)["events"]
        release = 0
        for index, note in enumerate(notes):
            first = note["at"]
            last = first+note["frames"]
            if note["file"] in files:
                if not index or index+1 == len(notes):
                    raise ValueError(f"Breath outside phrase break in {midi}")
                clearance.append((first-release, notes[index+1]["at"]-last))
            release = max(release, last)
    if not clearance:
        return {"breaths": 0}
    before, after = np.min(clearance, axis=0)*1000/RATE
    if min(before, after) <= 0:
        raise ValueError("Breath overlaps another MIDI note")
    return {"breaths": len(clearance), "before_ms": round(float(before), 2),
            "after_ms": round(float(after), 2)}


def summarize(rows):
    pairs = [(row[5], row[7]) for row in rows if row[5] and row[7]]
    if not pairs:
        raise ValueError("No comparable punctuation gaps")
    original, generated = np.asarray(pairs).transpose(1, 0, 2)
    error = np.abs(original-generated)
    return {"paired": len(pairs), "mean_absolute_p90_db": round(float(error[:,0].mean()), 3),
            "mean_absolute_envelope_db": round(float(error[:,1:].mean()), 3)}


def common(rows, baseline):
    """Keep identical reference intervals when alignments change eligibility."""
    with baseline.open(newline="") as stream:
        prior = {tuple(r[:4]): (int(r[4]), json.loads(r[5]), json.loads(r[7]))
                 for r in list(csv.reader(stream))[1:] if r[5] and r[7]}
    before, after = [], []
    for row in rows:
        key = tuple(map(str, row[:4]))
        if key not in prior or not row[5] or not row[7]:
            continue
        duration, ref, generated = prior[key]
        if duration != row[4] or ref != row[5]:
            raise ValueError("Reference pause changed")
        before.append((*row[:7], generated))
        after.append(row)
    return {"baseline": summarize(before), "current": summarize(after)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("csv", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inventory", action="store_true")
    mode.add_argument("--variant")
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if args.inventory and args.baseline:
        parser.error("Baseline comparison requires a rendered variant")
    model = json.loads((args.bank/"phrase-model.json").read_bytes())
    rows = list(inventory(args.folder, model) if args.inventory else paired(args.folder, model, args.variant))
    if not rows:
        raise ValueError("No aligned punctuation gaps")
    if args.variant:
        result = common(rows, args.baseline) if args.baseline else summarize(rows)
        print(json.dumps({**result, **audit_rests(args.folder, args.bank, args.variant)}))
    with args.csv.open("x", newline="") as stream:
        writer = csv.writer(stream)
        header = ["case","index","mark","count","original_ms","original_db"]
        writer.writerow(header if args.inventory else header+["generated_ms","generated_db"])
        writer.writerows(rows)
