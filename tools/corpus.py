#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fetch, prepare or audit the four local books and their frozen splits."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "sounds/speech"
sys.path.insert(0, str(SRC))
from fetch_corpus import BOOKS, HOLDOUT
from reserve_book import RESERVED

NAMES = {"frankenstein":"frankenstein", "guide-to-men":"guide",
         "war-of-the-worlds":"war", "black-beauty":"beauty"}


def book_path(work,book):
    return work if book=="frankenstein" else work/"additional"/book


def run(script,*args):
    subprocess.run([sys.executable,SRC/script,*args],check=True)


def prepare(base,book,recognizer,jobs):
    corpus = base/"alignment"
    if not (corpus/"clips.json").exists():
        run("prepare_corpus.py",base/"source",corpus,"--book",book,
            "--ffmpeg","ffmpeg","--recognizer",recognizer,"--jobs",str(jobs))
    grids = base/("full-textgrids" if book=="frankenstein" else "textgrids")
    if not any(grids.rglob("*.TextGrid")):
        subprocess.run(["mfa","align",corpus/"clips","english_uk_mfa","english_mfa",grids,
                        "--single_speaker","--num_jobs",str(jobs),"--temporary_directory",base/"mfa"],
                       check=True)
    if book in RESERVED and not (base/"frozen").exists():
        run("reserve_book.py",corpus,grids,base/"frozen","--book",book)


def audit(work):
    expected = json.loads((ROOT/"protocol/inventory.json").read_bytes())
    sources = []
    for book,label in NAMES.items():
        base = book_path(work,book)
        corpus = base/("alignment" if book=="frankenstein" else "frozen")
        grids = base/("full-textgrids" if book=="frankenstein" else "textgrids")
        encoded = (corpus/"clips.json").read_bytes()
        manifest = json.loads(encoded)
        reserved = set(RESERVED.get(book,HOLDOUT))
        if {row["track"] for row in manifest if row["role"]=="holdout"}!=reserved:
            raise ValueError(f"Unexpected held-out chapters in {book}")
        if hashlib.sha256(encoded).hexdigest()!=expected[label]["manifest_sha256"]:
            raise ValueError(f"Manifest drift for {book}. Inspect sources and tools before training.")
        aligned = {p.stem for p in grids.rglob("*.TextGrid")}
        if book=="frankenstein":
            protocol = json.loads((ROOT/"protocol/frankenstein.json").read_bytes())
            if not all(r in manifest and r["id"] in aligned for r in protocol["blind_excerpts"]):
                raise ValueError("Missing frozen Frankenstein passages")
        train = [r for r in manifest if r["role"]=="inventory" and r["id"] in aligned]
        if len(train)!=expected[label]["aligned_clips"] or {r["track"] for r in train}!=set(expected[label]["tracks"]):
            raise ValueError(f"Inventory mismatch for {book}")
        sources.extend(["--book",label,corpus,grids])
        print(book,len(train),"aligned inventory clips")
    return sources


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["fetch","prepare","audit","merge"])
    cli.add_argument("--work",type=Path,default=ROOT/"local/cori-speech")
    cli.add_argument("--recognizer",type=Path)
    cli.add_argument("--jobs",type=int,default=4)
    args = cli.parse_args()
    work = args.work.resolve()
    if args.stage in ("audit","merge"):
        sources = audit(work)
        if args.stage=="merge":
            run("merge_inventory.py",work/"four-books",*sources)
        return
    if args.stage=="prepare" and not (args.recognizer and args.recognizer.is_dir()):
        cli.error("Select a local Vosk model directory with --recognizer")
    for book in BOOKS:
        base = book_path(work,book)
        if args.stage=="fetch":
            run("fetch_corpus.py",base/"source","--book",book,"--jobs",str(args.jobs))
        else:
            prepare(base,book,args.recognizer,args.jobs)


if __name__=="__main__":
    main()
