#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure recording compatibility before downloading whole catalogue books."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from urllib.parse import quote, unquote, urlsplit

import numpy as np
import parselmouth
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"sounds/speech"))
from fetch_corpus import ARCHIVE, fetch

CATALOGUE = ROOT/"local/cori-speech/catalog-92"
RATE = 16000


def archive_item(book):
    link = urlsplit(book["url_iarchive"])
    parts = link.path.strip("/").split("/")
    if (link.hostname not in {"archive.org", "www.archive.org"} or
            len(parts) != 2 or parts[0] != "details"):
        raise ValueError("Expected a single Internet Archive item")
    return parts[1]


def original(section, files, item):
    link = urlsplit(section["listen_url"])
    folder, name = link.path.rsplit("/", 1)
    if folder != f"/download/{item}":
        raise ValueError("Section and book use different archive items")
    name = unquote(name)
    if name in files:
        entry = files[name]
        if entry.get("source") == "derivative":
            entry = files[entry["original"]]
    else:
        stem = name.removesuffix("_64kb.mp3")
        if f"{stem}_128kb.mp3" in files:
            entry = files[f"{stem}_128kb.mp3"]
        else:
            entry = files[f"{stem}.mp3"]
    if entry.get("source") != "original":
        raise ValueError("Could not identify the original MP3")
    return entry


def archive_metadata(book, folder):
    item = archive_item(book)
    metadata = folder/"archive-metadata.json"
    if not metadata.exists():
        fetch(f"{ARCHIVE}/metadata/{item}", metadata)
    item_data = json.loads(metadata.read_bytes())
    if item_data["metadata"]["identifier"] != item:
        raise ValueError("Archive item changed")
    files = {f["name"]: f for f in item_data["files"] if f["name"].lower().endswith(".mp3")}
    return item, files


def probe(path, at=60):
    pcm = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-ss", str(at),
                                   "-i", str(path), "-t", "30", "-ar", str(RATE), "-ac", "1",
                                   "-f", "f32le", "-"])
    x = np.frombuffer(pcm, dtype="<f4")
    if len(x) < RATE*29:
        raise ValueError("Incomplete 30-second probe")
    f, power = welch(x, fs=RATE, nperseg=2048)
    pitch = parselmouth.Sound(x.astype(float), RATE).to_pitch(.01, 80, 450).selected_array["frequency"]
    windows = x[:len(x)//320*320].reshape(-1, 320)
    energy = np.mean(windows**2, axis=1)
    active = energy[energy > np.percentile(energy, 95)*.001]
    if not len(active) or not power.sum():
        raise ValueError("Silent probe")
    return dict(level_db=float(10*np.log10(active.mean())),
                low_fraction=float(power[(f >= 150) & (f < 400)].sum()/power.sum()),
                high_fraction=float(power[(f >= 2500) & (f < 7300)].sum()/power.sum()),
                voiced_fraction=float((pitch > 0).mean()),
                f0_hz=float(np.median(pitch[pitch > 0])) if (pitch > 0).any() else None)


def scan(book, root):
    if any([str(reader["reader_id"]) for reader in section["readers"]] != ["92"]
           for section in book["sections"]):
        raise ValueError("Unexpected narrator credit")
    folder = root/book["id"]
    folder.mkdir(exist_ok=True)
    item, files = archive_metadata(book, folder)
    sections = book["sections"]
    rows = []
    for i in sorted({0, len(sections)//2}):
        section = sections[i]
        entry = original(section, files, item)
        path = folder/f"{section['section_number']}-probe.mp3"
        if not path.exists():
            tmp = path.with_suffix(".partial")
            subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "35",
                            "--range", "0-6291455", "--max-filesize", "6291456",
                            f"{ARCHIVE}/download/{item}/{quote(entry['name'])}", "-o", str(tmp)], check=True)
            tmp.replace(path)
        rows.append(dict(section=section["section_number"], file=entry["name"], **probe(path)))
    print(book["id"], book["title"], rows, flush=True)
    return dict(project=book["id"], title=book["title"], archive=item, probes=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("projects", nargs="+")
    args = cli.parse_args()
    catalogue = {book["id"]: book for book in json.loads((CATALOGUE/"solo-english.json").read_bytes())}
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        tasks = {key: pool.submit(scan, catalogue[key], args.output) for key in args.projects}
        results = []
        for key, result in tasks.items():
            try:
                results.append(result.result())
            except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as exc:
                print(key, str(exc), flush=True)
    (args.output/"report.json").write_text(json.dumps(results, indent=2)+"\n")
    if not results:
        cli.exit(1, "No source probes completed\n")
