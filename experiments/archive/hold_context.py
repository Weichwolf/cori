#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Collect actual text-side requests for held vowels in inventory phrases."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from experiments.archive.bank import RATE
from inference.frontend.text import WORD, chunks
from experiments.archive.book_cases import audit_bank
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.speech import Voice, read_voice
from inference.frontend.lexicon import read_lexicon


def requests(directory, clips, all_notes=False):
    bank = read_voice(directory)
    voice = Voice(bank,read_lexicon(directory/"pronunciation.dict"))
    known = voice.lexicon.keys() | bank["observed_pronunciations"].keys()
    names = {u["file"] for u in bank["units"] if u.get("nucleus")}
    results = []
    for clip in clips:
        text = clip["text"]
        if not set(WORD.findall(chunks(text)))<=known:
            continue
        events = voice.plan(text)["events"]
        if all_notes:
            notes = [(e["file"],e.get("pitch_targets",[])) for e in events]
            results.append(dict(track=clip["track"],id=clip["id"],notes=notes))
            continue
        rows = []
        for left, middle, right in zip(events,events[1:],events[2:]):
            if middle["file"] not in names:
                continue
            label = middle["phones"][0]
            if left["phones"][-1]!=label or right["phones"][0]!=label:
                raise ValueError("Unexpected hold context")
            rows.append([left["file"],middle["file"],right["file"],
                         round(middle["pitch_targets"][0],2),
                         round(1000*(middle["stop"]-middle["centre"])/RATE)])
        results.append(dict(track=clip["track"],id=clip["id"],holds=rows))
    return results


def collect(corpus, directory, jobs, *, all_notes=False):
    audit_bank(directory,read_voice(directory),EXCLUDED)
    clips = json.loads((corpus/"clips.json").read_bytes())
    if not clips or any(c["role"]!="inventory" or c["track"] in EXCLUDED for c in clips):
        raise ValueError("Expected isolated inventory")
    clips = [c for c in clips if c["track"]<100]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        work = [pool.submit(requests,directory,clips[i::jobs],all_notes) for i in range(jobs)]
        rows = [r for future in work for r in future.result()]
    return sorted(rows,key=lambda r:r["id"])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus","bank","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--jobs",type=int,default=4)
    args = cli.parse_args()
    data = collect(args.corpus,args.bank,args.jobs)
    print(len(data),"texts",sum(len(c["holds"]) for c in data),"holds")
    with args.output.open("x") as out:
        json.dump(data,out,separators=(",",":"))
