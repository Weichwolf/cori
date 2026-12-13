#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fetch, prepare or audit the four local books and their frozen splits."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT
sys.path.insert(0, str(SRC))
from training.corpus.corpus_split import HOLDOUT, RESERVED, TRACK_OFFSETS, source_role
from training.corpus.fetch_corpus import BOOKS

NAMES = {"frankenstein":"frankenstein", "guide-to-men":"guide",
         "war-of-the-worlds":"war", "black-beauty":"beauty"}


def book_path(work,book):
    return work if book=="frankenstein" else work/"additional"/book


def run(script,*args):
    subprocess.run([sys.executable, "-m", script, *args],check=True)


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
        run('training.corpus.prepare_corpus',base/"source",corpus,"--book",book,
            "--ffmpeg","ffmpeg","--recognizer",recognizer,"--jobs",str(jobs))
    grids = base/("full-textgrids" if book=="frankenstein" else "textgrids")
    align_partitions(base, book, corpus, grids, jobs)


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
    from training.corpus.alignment_io import read_tier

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


def inspect_book(work, book, expected):
    base = book_path(work, book)
    corpus = base / "alignment"
    grids = base / ("full-textgrids" if book == "frankenstein" else "textgrids")
    encoded = (corpus / "clips.json").read_bytes()
    manifest = json.loads(encoded)
    frozen = (ROOT / "experiments/protocols" / f"{book}.json").read_bytes()
    protocol = json.loads(frozen)
    if expected["manifest_sha256"] != protocol["manifest_sha256"]:
        raise ValueError(f"Inconsistent historical protocol for {book}")
    aligned, unknown = inspect_grids(book, base, manifest, grids)
    check_split(book, manifest, protocol, aligned)
    train = [r for r in manifest if r["role"] == "inventory" and r["id"] in aligned]
    if {r["track"] for r in train} != set(expected["tracks"]):
        raise ValueError(f"Inventory track mismatch for {book}")
    skipped = sorted(r["id"] for r in manifest if r["role"] == "inventory" and r["id"] not in aligned)
    report = {
        "manifest_sha256": hashlib.sha256(encoded).hexdigest(),
        "protocol_sha256": hashlib.sha256(frozen).hexdigest(),
        "aligned_clips": len(train),
        "aligned_seconds": round(sum(r["duration"] for r in train), 3),
        "unaligned_ids": skipped,
        "unknown_phones": unknown,
    }
    return report, corpus, grids


def check_inventory_lock(reports, approved):
    changed = sorted(book for book in reports.keys() | approved.keys()
                     if reports.get(book) != approved.get(book))
    if changed:
        raise ValueError(f"Inventory drift for {changed}. Inspect sources before training.")


def audit(work, inspect_only=False):
    historical = json.loads((ROOT / "experiments/protocols/inventory.json").read_bytes())
    reports = {}
    sources = []
    for book, label in NAMES.items():
        old = historical[label]
        report, corpus, grids = inspect_book(work, book, old)
        reports[book] = report
        sources.extend(["--book", label, corpus, grids])
        print(f"{book}: {report['aligned_clips']} aligned inventory clips, "
              f"{report['aligned_seconds']/3600:.3f} h, {len(report['unaligned_ids'])} skipped, "
              f"{report['unknown_phones']} unknown phones, 12 frozen passages verified. "
              f"Change from historical inventory: {report['aligned_clips']-old['aligned_clips']:+d} clips, "
              f"{report['aligned_seconds']-old['aligned_seconds']:+.3f} s", file=sys.stderr)
    if inspect_only:
        print(json.dumps(reports, indent=2))
        return
    lock = ROOT / "experiments/protocols/isolated-inventory.json"
    if not lock.is_file():
        raise ValueError("Missing reviewed inventory. Run inspect and compare with the historical protocol.")
    check_inventory_lock(reports, json.loads(lock.read_bytes()))
    return sources


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["fetch","prepare","inspect","audit","merge"])
    cli.add_argument("--work",type=Path,default=ROOT/"local/cori-speech")
    cli.add_argument("--recognizer",type=Path)
    cli.add_argument("--jobs",type=int,default=4)
    args = cli.parse_args()
    work = args.work.resolve()
    if args.stage == "inspect":
        audit(work, inspect_only=True)
        return
    if args.stage in ("audit","merge"):
        sources = audit(work)
        if args.stage=="merge":
            run('training.corpus.merge_inventory',work/"four-books",*sources)
        return
    if args.stage=="prepare" and not (args.recognizer and args.recognizer.is_dir()):
        cli.error("Select a local Vosk model directory with --recognizer")
    for book in BOOKS:
        base = book_path(work,book)
        if args.stage=="fetch":
            run('training.corpus.fetch_corpus',base/"source","--book",book,"--jobs",str(args.jobs))
        else:
            prepare(base,book,args.recognizer,args.jobs)


if __name__=="__main__":
    main()
