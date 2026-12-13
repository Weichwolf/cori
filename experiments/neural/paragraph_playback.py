#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze complete validation passages with original blank lines before scoring."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.fit.paragraph_trials import WORK, VALID, check, clauses, offsets, passages
from experiments.neural.transition_playback import masks, insert, freeze, word_clock, RATE, STEP, paired


def records(work, *, long_clauses=False, transitions=False, training=False, expressive=False,
            dialogue=False, singles=False, reopenings=False):
    units = json.loads((work/"clause-units.json").read_bytes())
    texts = {}
    for row in json.loads((work/"four-books/clips.json").read_bytes()):
        check(row)
        texts[row["id"]] = row["text"]
    parts, groups = [], []
    for name, rows in sorted(units.items()):
        held = int(name.split("-")[0]) in VALID
        for group in passages(rows):
            prev = ""
            for _, _, _, _, words, mark, _ in group:
                parts.append((words, mark, prev, held))
                prev = mark
            groups.append((name, group, held))
    checked = masks(work, parts, reopenings=True) if reopenings else (masks(work, parts), None)
    flags = checked[0].tolist()
    renewed = checked[1].tolist() if reopenings else None
    pos = 0
    last = None
    for name, group, held in groups:
        size = sum(len(r[4]) for r in group)
        q = flags[pos:pos+size]
        reopened = None if renewed is None else renewed[pos:pos+size]
        pos += size
        if held == training:
            continue
        if last != name:
            last = name
            tokens = list(clauses(texts[name], complete=True))
            breaks = offsets(texts[name])
            if long_clauses or transitions or expressive or dialogue or singles:
                from inference.models.reading_paragraphs import unmarked
                layout = unmarked(texts[name], {2:2,3:3})
            cursor = index = 0
        out = ""
        for _, _, _, _, words, mark, _ in group:
            while tokens[cursor] != (words, mark):
                index += len(tokens[cursor][0])
                cursor += 1
            if out:
                out += "\n\n" if index in breaks else " "
            if long_clauses or transitions or expressive or dialogue or singles:
                for i,word in enumerate(words):
                    if i:
                        out += "\n"*layout[index+i] if index+i in layout else " "
                    out += word
                out += mark
            else:
                out += " ".join(words)+mark
            cursor += 1
            index += len(words)
        if dialogue:
            eligible = any(q) and not all(q)
        elif expressive:
            eligible = any(row[5] in ("?", "!") for row in group)
        elif singles:
            eligible = len(group) == 1
        elif transitions:
            eligible = len(group) >= 2
        else:
            eligible = any(len(row[4]) >= 18 for row in group) if long_clauses else "\n\n" in out
        if eligible:
            yield name, group, insert(out, q, reopened), np.array(q)


def quiet(wave, rate, start, stop, threshold):
    """Longest run of quiet 20 ms windows within 450 ms of the aligned gap."""
    hop = round(rate*.02)
    frames = wave[:len(wave)//hop*hop].astype(float).reshape(-1, hop)
    power = np.mean(frames**2, axis=1)
    a = max(0, round((start-.45)*rate/hop))
    b = round((stop+.45)*rate/hop)
    mask = power[a:b] < power.max()*10**(-threshold/10)
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return int((edges[1::2]-edges[::2]).max(initial=0)*20)


def score(work, output, data, models):
    from scipy.io import wavfile
    rows = []
    for key, (name, group, text, _) in data.items():
        if int(name.split("-")[0]) not in VALID:
            raise ValueError("Validation only")
        controls = {m: np.load(output/m/(key+".npy")) for m in models}
        index = 0
        with np.load(work/"control-all"/(name+".npz")) as target:
            for row, nxt in zip(group, group[1:]):
                index += len(row[4])
                if index not in offsets(text) or row[5] not in ".!?":
                    continue
                idx = target["idx"][row[0]:nxt[1]]
                active = target["labels"][idx] != "#"
                left = np.flatnonzero(active & (idx < row[3]))[-1]
                right = np.flatnonzero(active & (idx >= row[3]))[0]
                gap = (right-left-1)*10
                wave = target["x"]
                start = (row[0]+left+1)/100
                stop = (row[0]+right)/100
                times = {str(db): quiet(wave, 16000, start, stop, db) for db in (25, 30, 35)}
                acoustic = {db: {} for db in times}
                errors = {}
                for m, frames in controls.items():
                    silence = (word_clock(frames) == index-1) & (frames[:, 2] == models[m])
                    errors[m] = float(silence.sum()*1000*STEP/RATE-gap)
                    rate, y = wavfile.read(output/m/(key+".wav"))
                    indices = np.flatnonzero(silence)
                    for db, ms in times.items():
                        acoustic[db][m] = quiet(y, rate, indices[0]*STEP/rate,
                                                (indices[-1]+1)*STEP/rate, int(db))-ms
                rows.append(dict(key=key, gap=int(gap), errors=errors, times=times, **acoustic))
    (output/"gaps.json").write_text(json.dumps(rows, indent=2))
    for db in ("25", "30", "35"):
        for m in models:
            print(db, m, round(np.mean([abs(r[db][m]) for r in rows]), 1),
                  paired(rows, db, next(iter(models)), m))
    for model in models:
        err = np.abs([r["errors"][model] for r in rows])
        print(model, len(err), err.mean(), np.median(err), np.percentile(err, 90),
              paired(rows, "errors", next(iter(models)), model))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("folders", type=Path, nargs="+")
    args = cli.parse_args()
    torch.set_num_threads(1)
    work = WORK/"dash-joins"
    data = {f"{n}-{g[0][0]}": (n,g,t,q) for n,g,t,q in records(work)}
    args.output.mkdir()
    (args.output/"scripts.json").write_text(json.dumps({k:v[2] for k,v in data.items()}, indent=2))
    models = {}
    for folder in args.folders:
        state = torch.load(folder/"attention.pt", weights_only=True, map_location="cpu")
        freeze(state, data, args.output/folder.name)
        models[folder.name] = state["vocab"]["#"]
        print("frozen", folder.name, len(data), flush=True)
    score(work, args.output, data, models)
