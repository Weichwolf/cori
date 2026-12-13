#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Locate lost word separators and realign changed inventory clips in isolation."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK
from inference.frontend.text import WORD, chunks
from training.corpus.control_data import check
from training.corpus.splits import VALID
from training.corpus.corpus_split import TRACK_OFFSETS, EXCLUDED
from training.corpus.prepare_corpus import clean, book_chapters, BOOKS
from training.corpus.realign_book import extend


def boundaries(source):
    """Index lost separators in the ASCII transcript without changing clip offsets."""
    marked = clean(re.sub("[—–“”]", "\x01", source))
    text = marked.replace("\x01", "")
    if text != clean(source):
        raise ValueError("Unexpected source normalization")
    offsets = set()
    for n, match in enumerate(re.finditer("\x01", marked)):
        i = match.start()-n
        if 0 < i < len(text) and text[i-1:i+1].isalpha():
            offsets.add(i)
    return text, sorted(offsets)


def corrected(source, clips):
    text, offsets = boundaries(source)
    cursor = 0
    for clip in clips:
        check(clip)
        raw = clip["text"]
        start = text.index(raw, cursor)
        cursor = start+len(raw)
        splits = [i-start for i in offsets if start < i < cursor]
        # D—n is an elided word in Frankenstein.
        splits = [i for i in splits if raw[i-1:i+1] != "dn" or
                  (i > 1 and raw[i-2].isalpha()) or (i+1 < len(raw) and raw[i+1].isalpha())]
        if splits:
            new = raw
            for i in reversed(splits):
                new = new[:i]+" "+new[i:]
            yield dict(clip, text=new, splits=splits)


def audit():
    clips = json.loads((WORK/"four-books/clips.json").read_bytes())
    by_track = defaultdict(list)
    for row in clips:
        check(row)
        by_track[row["track"]].append(row)
    for book, offset in TRACK_OFFSETS.items():
        root = WORK if not offset else WORK/"additional"/book
        source = (root/"source"/BOOKS[book][3]).read_text(encoding="utf-8-sig")
        for track, text in enumerate(book_chapters(source, book), offset+1):
            if track in EXCLUDED:
                continue
            for row in corrected(text, by_track[track]):
                yield row, root/"alignment/clips/cori"/(row["id"]+".wav")


def align(selected, output, models):
    output.mkdir()
    rows = [row for row, _ in selected]
    (output/"clips.json").write_text(json.dumps(rows, indent=2))
    with TemporaryDirectory(dir=output) as tmp:
        scratch = Path(tmp).resolve()
        root = scratch/"mfa"
        root.mkdir()
        (root/"pretrained_models").symlink_to(models.resolve(strict=True))
        def run(*args):
            env = dict(os.environ, MFA_ROOT_DIR=str(root), OMP_NUM_THREADS="1")
            env.pop("PYTHONPATH", None)
            subprocess.run(["mfa", *args], check=True, env=env, timeout=900)
        clips = scratch/"input/cori"
        clips.mkdir(parents=True)
        words = set()
        for row, path in selected:
            check(row)
            dest = clips/path.name
            dest.symlink_to(path.resolve(strict=True))
            dest.with_suffix(".lab").write_text(chunks(row["text"])+"\n")
            words.update(WORD.findall(chunks(row["text"])))
        lex = extend(WORK/"hard20/pronunciation.dict", words, scratch, run, {})
        run("align", clips.parent, lex, "english_mfa", output.resolve()/"aligned",
            "--num_jobs", "2", "--single_speaker", "--clean", "--temporary_directory", scratch/"work")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("models", type=Path)
    args = cli.parse_args()
    args.output.mkdir()
    data = list(audit())
    for held, split in [(True, "validation"), (False, "training")]:
        selected = [(r, p) for r, p in data if (r["track"] in VALID) == held]
        print(split, len(selected), sum(len(r["splits"]) for r, _ in selected), flush=True)
        align(selected, args.output/split, args.models)
