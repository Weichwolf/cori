# SPDX-License-Identifier: GPL-3.0-only
"""Extract a balanced Piper corpus from Cori's verified clause alignments."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from inference.models.vocoder import RATE
from training.corpus.alignment_io import RATE as ORIGINAL, load_pcm
from training.corpus.control_data import check
from training.corpus.splits import VALID


def utterances(spans):
    """Group adjacent complete clauses without crossing holes in the alignment."""
    group = []
    for span in spans:
        if group and (span[0] != group[-1][1] or span[2] != group[-1][3]):
            group = []
        group.append(span)
        if span[5] in (".", "?", "!", ";", ":"):
            yield group
            group = []


def long_units(spans):
    """Keep intact clauses at alignment holes and split long material only at punctuation."""
    group = []
    for span in spans:
        if group and (span[0] != group[-1][1] or span[2] != group[-1][3]
                      or span[1]-group[0][0] > 1600):
            yield group
            group = []
        group.append(span)
        if span[5] in (".", "?", "!", ";", ":"):
            yield group
            group = []
    if group:
        yield group


def candidates(source, inventory, expected, *, extended=False):
    clips = {row["id"]: row for row in json.loads((inventory/"clips.json").read_bytes())}
    units = json.loads((source/"clause-units.json").read_bytes())
    for name, spans in units.items():
        row = clips[name]
        check(row)
        track = row["track"]
        book = track//100
        if book not in expected:
            raise ValueError(f"Unexpected track in {source}: {track}")
        if track in VALID:
            continue
        for parts in (long_units if extended else utterances)(spans):
            start = parts[0][0]
            end = parts[-1][1]
            minimum, maximum = (150, 1600) if extended else (200, 850)
            if not minimum <= end-start <= maximum:
                continue
            key = f"{name}-{start:04}"
            text = " ".join(" ".join(words)+mark for _, _, _, _, words, mark, _ in parts)
            yield book, key, row, start, end, text


def prepare(root, output, per_book, seed, *, cap_by_availability=False, extended=False):
    catalog = root/"catalog-92/sources"
    original = root/"dash-joins"
    secret = catalog/"secret-agent-v2/inventory"
    seacole = catalog/"seacole/inventory"
    inventory = [(original, original/"four-books", range(4)), (secret, secret, (5,)),
                 (seacole, seacole, (7,))]
    if extended:
        moving = catalog/"moving-pictures/inventory"
        inventory.append((moving, moving, (8,)))
    by_book = defaultdict(list)
    for source, data, books in inventory:
        for book, key, row, start, end, text in candidates(source, data, books, extended=extended):
            priority = sha256(f"{seed}:{key}".encode()).digest()
            by_book[book].append((priority, key, row, start, end, text, data/"decoded"))
        minimum = 1 if cap_by_availability else per_book
        if any(len(by_book[book]) < minimum for book in books):
            raise ValueError(f"Insufficient aligned inventory in {source}")

    audio_dir = output/"audio"
    audio_dir.mkdir(parents=True)
    cache = {}
    manifest = []
    with (output/"train.csv").open("x", encoding="utf-8", newline="\n") as table:
        for book in sorted(by_book):
            for _, key, row, start, end, text, folder in sorted(by_book[book])[:per_book]:
                track = row["track"]
                pcm = load_pcm(folder, track, cache)
                offset = round(row["offset_seconds"]*ORIGINAL)
                a, b = offset+441*start, offset+441*end
                if not 0 <= a < b <= len(pcm):
                    raise ValueError(f"Aligned span outside the decoded track: {key}")
                chunk = resample_poly(pcm[a:b].astype(np.float32), 1, 2)
                sample = np.rint(chunk).clip(-32768, 32767).astype(np.int16)
                path = audio_dir/(key+".wav")
                wavfile.write(path, RATE, sample)
                table.write(f"{path.name}|{text}\n")
                manifest.append(dict(id=key, track=track, clip=row["id"], first_sample=a, last_sample=b,
                                     samples=len(sample), sha256=sha256(path.read_bytes()).hexdigest(),
                                     text=text))

    report = dict(seed=seed, per_book=per_book, sample_rate=RATE, train=manifest)
    if extended:
        report["extended"] = True
    if cap_by_availability:
        report["cap_by_availability"] = True
    (output/"inventory.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(len(manifest), "utterances", round(sum(x["samples"] for x in manifest)/RATE/3600, 3), "hours")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--per-book", type=int, default=128)
    cli.add_argument("--seed", type=int, default=418)
    cli.add_argument("--extended", action="store_true")
    cli.add_argument("--cap-by-availability", action="store_true",
                     help="Include every eligible utterance for books below the per-book limit")
    args = cli.parse_args()
    if args.per_book < 1:
        cli.error("Expected a positive number of utterances per book")
    prepare(args.source, args.output, args.per_book, args.seed,
            cap_by_availability=args.cap_by_availability, extended=args.extended)
