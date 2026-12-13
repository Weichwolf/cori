#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Assemble existing aligned source books as one training-only corpus."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from training.corpus.corpus_split import EXCLUDED


def check_inventory_track(row):
    if row["track"] in EXCLUDED or not row["id"].startswith(f"{row['track']:02}-"):
        raise ValueError(f"Reserved or inconsistent inventory track for {row['id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--book", action="append", nargs=3, required=True,
                        metavar=("NAME", "CORPUS", "TEXTGRIDS"),
                        help="An aligned book, with its own disjoint track numbers")
    args = parser.parse_args()
    tracks = {}
    paragraphs = {}
    sources = {}
    seen_tracks = set()
    for name, corpus_path, grid_path in args.book:
        corpus = Path(corpus_path)
        manifest = (corpus/"clips.json").read_bytes()
        aligned = {path.stem:path for path in Path(grid_path).rglob("*.TextGrid")}
        matched = defaultdict(list)
        omitted = 0
        for row in json.loads(manifest):
            if row["role"]!="inventory":
                continue
            check_inventory_track(row)
            if row["id"] not in aligned:
                omitted += 1
                continue
            if row["id"] in paragraphs:
                raise ValueError(f"Duplicate inventory clip {row['id']}")
            matched[row["track"]].append(row)
            paragraphs[row["id"]] = row,aligned[row["id"]]
        if not matched or name in sources:
            raise ValueError(f"Expected a unique nonempty aligned book for {name}")
        collision = set(matched)&seen_tracks
        if collision:
            raise ValueError(f"Overlapping track numbers in {name}: {sorted(collision)}")
        seen_tracks.update(matched)
        for track in matched:
            file = corpus/"decoded"/f"{track:02}.wav"
            if not file.is_file():
                raise ValueError(f"No decoded source for track {track}")
            tracks[track] = file
        sources[name] = {
            "manifest_sha256": sha256(manifest).hexdigest(),
            "tracks": sorted(matched),
            "aligned_clips": sum(len(rows) for rows in matched.values()),
            "unaligned_inventory_clips": omitted,
            "aligned_seconds": round(sum(row["duration"] for rows in matched.values() for row in rows),3),
        }

    args.output.mkdir(parents=True)
    decoded = args.output/"decoded"
    grids = args.output/"textgrids"
    decoded.mkdir()
    grids.mkdir()
    for track,file in sorted(tracks.items()):
        (decoded/f"{track:02}.wav").symlink_to(file.resolve())
    for ident,(_,file) in sorted(paragraphs.items()):
        (grids/f"{ident}.TextGrid").symlink_to(file.resolve())
    packed = [row for row,_ in sorted(paragraphs.values(),key=lambda entry:
              (entry[0]["track"],entry[0]["offset_seconds"]))]
    (args.output/"clips.json").write_text(json.dumps(packed,ensure_ascii=False,indent=2)+"\n")
    (args.output/"sources.json").write_text(json.dumps(sources,ensure_ascii=False,indent=2)+"\n")
    print(f"{len(packed):,} aligned clips from {len(tracks)} inventory tracks")


if __name__=="__main__":
    main()
