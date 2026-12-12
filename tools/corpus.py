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
from corpus_split import HOLDOUT, RESERVED, TRACK_OFFSETS, source_role
from fetch_corpus import BOOKS

NAMES = {"frankenstein":"frankenstein", "guide-to-men":"guide",
         "war-of-the-worlds":"war", "black-beauty":"beauty"}


def book_path(work,book):
    return work if book=="frankenstein" else work/"additional"/book


def run(script,*args):
    subprocess.run([sys.executable,SRC/script,*args],check=True)


def partition_clips(book, manifest):
    """Keep MFA normalization statistics local to each split."""
    groups = {}
    for row in manifest:
        track = row["track"]
        number = track - TRACK_OFFSETS[book]
        if not 1 <= number <= BOOKS[book][2]:
            raise ValueError(f"Track {track} does not belong to {book}")
        role = source_role(book, number)
        if row["role"] != role or not row["id"].startswith(f"{track:02}-"):
            raise ValueError(f"Unexpected track or role for {book} {row['id']}")
        group = "development" if track == 6 else role
        groups.setdefault(group, []).append(row["id"])
    return groups


def align_partitions(base, book, corpus, grids, jobs):
    manifest = json.loads((corpus / "clips.json").read_bytes())
    groups = partition_clips(book, manifest)
    if grids.exists() and any(p.is_dir() and p.name not in groups for p in grids.iterdir()):
        raise ValueError(f"Move previous combined grids out of {grids} before realigning")
    for group, clips in groups.items():
        output = grids / group
        if (output / ".complete").is_file():
            continue
        root = base / "mfa" / group
        inputs = root / "input" / "cori"
        inputs.mkdir(parents=True, exist_ok=True)
        names = {clip + suffix for clip in clips for suffix in (".lab", ".wav")}
        if any(p.name not in names for p in inputs.iterdir()):
            raise ValueError(f"Unexpected alignment input in {inputs}")
        for name in sorted(names):
            target = (corpus / "clips" / "cori" / name).resolve(strict=True)
            link = inputs / name
            if not link.is_symlink():
                link.symlink_to(target)
            elif link.resolve() != target:
                raise ValueError(f"Incorrect clip link: {link}")
        subprocess.run(["mfa", "align", inputs.parent, "english_uk_mfa", "english_mfa",
                        output, "--single_speaker", "--num_jobs", str(jobs),
                        "--temporary_directory", root / "temp", "--clean"], check=True)
        (output / ".complete").touch()


def prepare(base,book,recognizer,jobs):
    corpus = base/"alignment"
    if not (corpus/"clips.json").exists():
        run("prepare_corpus.py",base/"source",corpus,"--book",book,
            "--ffmpeg","ffmpeg","--recognizer",recognizer,"--jobs",str(jobs))
    grids = base/("full-textgrids" if book=="frankenstein" else "textgrids")
    align_partitions(base, book, corpus, grids, jobs)
    if book in RESERVED and not (base/"frozen").exists():
        run("reserve_book.py",corpus,grids,base/"frozen","--book",book)


def check_split(book, manifest, protocol, aligned):
    reserved = set(RESERVED.get(book, HOLDOUT))
    if set(protocol["excluded_bank_tracks"]) != reserved:
        raise ValueError(f"Protocol exclusions differ for {book}")
    rows = {}
    for row in manifest:
        clip = row["id"]
        expected_role = "holdout" if row["track"] in reserved else "inventory"
        if row["role"] != expected_role or not clip.startswith(f"{row['track']:02}-"):
            raise ValueError(f"Unexpected track or role for {book} {clip}")
        if clip in rows:
            raise ValueError(f"Duplicate clip in {book}: {clip}")
        rows[clip] = row
    if {r["track"] for r in manifest if r["role"] == "holdout"} != reserved:
        raise ValueError(f"Missing held-out chapters in {book}")
    excerpts = protocol["blind_excerpts"]
    if len(excerpts) != 12 or len({r["id"] for r in excerpts}) != 12:
        raise ValueError(f"Expected twelve distinct frozen passages in {book}")
    for row in excerpts:
        clip = row["id"]
        if row["role"] != "holdout" or rows.get(clip) != row or clip not in aligned:
            raise ValueError(f"Missing or changed frozen passage in {book}: {clip}")


def inspect_grids(book, base, manifest, grids):
    from build_bank import read_tier

    groups = partition_clips(book, manifest)
    partitions = {clip: group for group, clips in groups.items() for clip in clips}
    paths = {}
    for path in grids.rglob("*.TextGrid"):
        if path.relative_to(grids).parts[0] != partitions.get(path.stem):
            raise ValueError(f"Unexpected alignment partition for {path}")
        if path.stem in paths:
            raise ValueError(f"Duplicate TextGrid in {book}: {path.stem}")
        paths[path.stem] = path
    unknown = 0
    for row in manifest:
        clip = row["id"]
        label = base / "alignment" / "clips" / "cori" / f"{clip}.lab"
        if label.read_text().strip() != row["text"].strip():
            raise ValueError(f"Transcript mismatch in {book}: {clip}")
        if clip not in paths:
            continue
        phones = read_tier(paths[clip], "phones")
        if not phones or not read_tier(paths[clip], "words"):
            raise ValueError(f"Empty alignment in {book}: {clip}")
        if row["role"] == "inventory":
            unknown += sum(p in {"spn", "<unk>", "unk"} for _, _, p in phones)
    return set(paths), unknown


def audit(work):
    expected = json.loads((ROOT/"protocol/inventory.json").read_bytes())
    sources = []
    for book,label in NAMES.items():
        base = book_path(work,book)
        corpus = base/("alignment" if book=="frankenstein" else "frozen")
        grids = base/("full-textgrids" if book=="frankenstein" else "textgrids")
        encoded = (corpus/"clips.json").read_bytes()
        manifest = json.loads(encoded)
        protocol = json.loads((ROOT / "protocol" / f"{book}.json").read_bytes())
        digest = hashlib.sha256(encoded).hexdigest()
        if digest != expected[label]["manifest_sha256"] or digest != protocol["manifest_sha256"]:
            raise ValueError(f"Manifest drift for {book}: {digest}. Inspect sources before training.")
        aligned, unknown = inspect_grids(book, base, manifest, grids)
        check_split(book, manifest, protocol, aligned)
        train = [r for r in manifest if r["role"]=="inventory" and r["id"] in aligned]
        if len(train)!=expected[label]["aligned_clips"] or {r["track"] for r in train}!=set(expected[label]["tracks"]):
            raise ValueError(f"Inventory mismatch for {book}")
        sources.extend(["--book",label,corpus,grids])
        skipped = sum(r["role"] == "inventory" for r in manifest) - len(train)
        seconds = sum(r["duration"] for r in train)
        if skipped != expected[label]["unaligned_inventory_clips"] or abs(
                seconds - expected[label]["aligned_seconds"]) > 0.001:
            raise ValueError(f"Inventory duration or skip count changed for {book}")
        print(f"{book}: {len(train)} aligned inventory clips, {seconds/3600:.3f} h, "
              f"{skipped} skipped, {unknown} unknown phones, 12 frozen passages verified")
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
