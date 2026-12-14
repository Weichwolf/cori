#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fetch verified original MP3s and the pinned text of a catalogue pilot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import re
from pathlib import Path
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.corpus.prepare_willows import EDITIONS
from training.corpus.screen_catalogue import CATALOGUE, archive_metadata, original
from training.corpus.fetch_corpus import ARCHIVE, fetch, valid

EBOOK = {"carol": 46, "willows": 27805, "secret-agent": 974, "scarlet-letter": 33, "seacole": 23031,
         "moving-pictures": 19171}


def matches_section(edition, section, entry):
    n = int(section["section_number"])
    tag = int(str(entry["track"]).split("/")[0])
    if edition != "moving-pictures":
        return tag == n
    # The original 2009 files have odd track tags 01, 03, ... 49.
    # Titles 8 and 9 differ in punctuation between the two catalogues.
    return (tag == 2*n-1 and entry["name"] == f"movingpicturegirls_{n:02}_hope.mp3"
            and entry["title"].startswith(f"{n:02} - ")
            and re.findall(r"\w+", entry["title"]) == re.findall(r"\w+", section["title"])
            and abs(float(entry["length"])-int(section["playtime"])) <= 2)


def download(edition, output, selected, jobs):
    project, archive, offset, development, count = EDITIONS[edition]
    source = next(b for b in json.loads((CATALOGUE/"solo-english.json").read_bytes()) if b["id"] == project)
    reserved = {track-offset for track in development}
    if selected and not set(selected) <= reserved:
        raise ValueError("Select only reserved development sections")
    output.mkdir(parents=True, exist_ok=True)
    folder = output/"audio"
    folder.mkdir(exist_ok=True)
    item, files = archive_metadata(source, output)
    if item != archive:
        raise ValueError("Unexpected archive identifier")
    book = output/"book.txt"
    if not book.exists():
        identifier = EBOOK[edition]
        fetch(f"https://www.gutenberg.org/cache/epub/{identifier}/pg{identifier}.txt", book)
    digest = sha256(book.read_bytes()).hexdigest()
    protocol = json.loads((ROOT/"experiments/protocols"/f"{edition}-development.json").read_bytes())
    if digest != protocol["text_sha256"]:
        raise ValueError("The book text does not match the pinned edition")
    rows = []
    for section in source["sections"]:
        entry = original(section, files, item)
        n = int(section["section_number"])
        if ([str(r["reader_id"]) for r in section["readers"]] != ["92"] or
                not matches_section(edition, section, entry) or Path(entry["name"]).name != entry["name"]):
            raise ValueError(f"Inconsistent source metadata for section {n}")
        rows.append(dict(track=n, title=section["title"], name=entry["name"], size=int(entry["size"]),
                         md5=entry["md5"], role="development" if n in reserved else "inventory"))
    if [r["track"] for r in rows] != list(range(1, count+1)):
        raise ValueError("Expected the complete catalogue entry")
    manifest = dict(project=project, reader="92", archive=archive, text_sha256=digest, tracks=rows)
    (output/'corpus.json').write_text(json.dumps(manifest, indent=2)+"\n")

    def track(row):
        audio = folder/row["name"]
        if not valid(audio, row):
            fetch(f"{ARCHIVE}/download/{item}/{quote(audio.name)}", audio)
        if not valid(audio, row):
            raise ValueError(f"Unverified MP3 {audio}")
        print(row["track"], row["role"], row["size"], "bytes", flush=True)

    selected = set(selected) if selected else set(range(1, count+1))-reserved
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(track, [row for row in rows if row["track"] in selected]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("edition", choices=EDITIONS)
    cli.add_argument("output", type=Path)
    cli.add_argument("--development", type=int, nargs="+",
                     help="Fetch the specified reserved sections after freezing candidate audio")
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    download(args.edition, args.output, args.development, args.jobs)
