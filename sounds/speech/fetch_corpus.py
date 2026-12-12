#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Download and checksum the selected Cori Samuel recording and its book text."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
from urllib.parse import quote

ARCHIVE = "https://archive.org"
HOLDOUT = {6, 13, 22}
BOOKS = {
    "frankenstein": ("frankenstein_cs_librivox", 41445, 29, "frankenstein-1818.txt"),
    "guide-to-men": ("guidetomen_1002_librivox", 30630, 12, "book.txt"),
    "war-of-the-worlds": ("waroftheworlds_ver3_1710_librivox", 36, 27, "book.txt"),
    "black-beauty": ("blackbeauty_0910_librivox", 271, 49, "book.txt"),
}


def fetch(url, path):
    partial = path.with_suffix(path.suffix + ".partial")
    subprocess.run(["curl","-fsSL","--retry","2","--max-time","100",url,"-o",str(partial)],
                   check=True)
    partial.replace(path)


def valid(path, record):
    if not path.is_file() or path.stat().st_size != record["size"]:
        return False
    with path.open("rb") as raw:
        return file_digest(raw,"md5").hexdigest() == record["md5"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--book", choices=BOOKS, default="frankenstein")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    item, edition, expected, filename = BOOKS[args.book]
    source = args.output
    audio = source / "audio"
    audio.mkdir(parents=True,exist_ok=True)
    metadata = source / "archive-metadata.json"
    if not metadata.is_file():
        fetch(f"{ARCHIVE}/metadata/{item}",metadata)
    book = source / filename
    if not book.is_file():
        fetch(f"https://www.gutenberg.org/cache/epub/{edition}/pg{edition}.txt",book)
    catalogue = json.loads(metadata.read_text())
    if catalogue["metadata"]["identifier"] != item:
        raise ValueError(f"Catalogue does not match the selected {args.book} recording")
    tracks = []
    for entry in catalogue["files"]:
        if entry.get("format") != "VBR MP3":
            continue
        track = int(str(entry["track"]).split("/",1)[0])
        role = "holdout" if args.book=="frankenstein" and track in HOLDOUT else "inventory"
        tracks.append({"name":entry["name"],"title":entry["title"],"track":track,
                       "md5":entry["md5"],"size":int(entry["size"]),"role":role})
    tracks.sort(key=lambda entry:entry["track"])
    if [entry["track"] for entry in tracks] != list(range(1,expected+1)):
        raise ValueError(f"The source catalogue no longer matches the {expected}-track recording")
    corpus = source / "corpus.json"
    corpus.write_text(json.dumps(tracks,indent=2)+"\n")

    def verified_download(entry):
        destination = audio / entry["name"]
        if not valid(destination,entry):
            fetch(f"{ARCHIVE}/download/{item}/{quote(entry['name'])}",destination)
        if not valid(destination,entry):
            raise ValueError(f"Source checksum differs for {entry['name']}")
        return f"{entry['track']:02} {entry['role']} {entry['size']} bytes"

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for result in pool.map(verified_download,tracks):
            print(result,flush=True)


if __name__ == "__main__":
    main()
