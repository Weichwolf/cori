#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Create an immutable chapter split before an additional book enters training."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from bank import WORD


RESERVED = {
    "guide-to-men": (103, 109),
    "war-of-the-worlds": (203, 218),
    "black-beauty": (305, 337),
}
PER_CHAPTER = 6


def excerpts(rows, aligned, track):
    candidates = sorted(
        (row for row in rows if row["track"]==track and row["id"] in aligned
         and row["anchor_coverage"]>=.88 and row["offset_seconds"]>=20
         and 12<=len(WORD.findall(row["text"]))<=58),
        key=lambda row:row["offset_seconds"],
    )
    if len(candidates)<PER_CHAPTER:
        raise ValueError(f"Track {track} has only {len(candidates)} eligible aligned excerpts")
    return [candidates[round(i*(len(candidates)-1)/(PER_CHAPTER+1))]
            for i in range(1,PER_CHAPTER+1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alignment",type=Path)
    parser.add_argument("textgrids",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--book",choices=RESERVED,required=True)
    args = parser.parse_args()
    reserved = RESERVED[args.book]
    rows = json.loads((args.alignment/"clips.json").read_bytes())
    aligned = {path.stem for path in args.textgrids.rglob("*.TextGrid")}
    for row in rows:
        row["role"] = "holdout" if row["track"] in reserved else "inventory"
    selected = [row for track in reserved for row in excerpts(rows,aligned,track)]
    manifest = (json.dumps(rows,ensure_ascii=False,indent=2)+"\n").encode()
    protocol = {"source_book":args.book, "manifest_sha256":sha256(manifest).hexdigest(),
                "excluded_bank_tracks":list(reserved), "development_track":None,
                "blind_excerpts":selected}
    args.output.mkdir(parents=True)
    (args.output/"decoded").symlink_to((args.alignment/"decoded").resolve(),target_is_directory=True)
    (args.output/"textgrids").symlink_to(args.textgrids.resolve(),target_is_directory=True)
    (args.output/"clips.json").write_bytes(manifest)
    (args.output/"holdout.json").write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+"\n")
    print(f"{args.book}: {len(selected)} evaluation excerpts across tracks {reserved}")


if __name__=="__main__":
    main()
