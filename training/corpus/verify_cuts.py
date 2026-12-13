#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify frozen cuts against fresh MP3 decodes without returning reference features."""

import argparse
import json
from pathlib import Path
import sys
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.corpus.corpus import BOOKS, ROOT, TRACK_OFFSETS, book_path
from training.corpus.fetch_corpus import valid


def compare_pcm(path, rate, raw, start=0, duration=None):
    first = round(start * rate)
    count = round(duration * rate) if duration is not None else len(raw) // 2
    if first < 0 or count <= 0 or first + count > len(raw) // 2:
        raise ValueError(f"Invalid reference interval for {path.name}")
    with wave.open(str(path), "rb") as stream:
        if stream.getparams()[:4] != (1, 2, rate, count):
            raise ValueError(f"Unexpected WAV header in {path.name}")
        for offset in range(0, count, 65536):
            frames = min(count - offset, 65536)
            index = 2 * (first + offset)
            if stream.readframes(frames) != raw[index:index + frames * 2]:
                raise ValueError(f"Reference PCM differs for {path.name}")


def check(book):
    from training.corpus.prepare_corpus import ASR_RATE, SOURCE_RATE, book_chapters, clean, decode

    base = book_path(ROOT / "local/cori-speech", book)
    source = base / "source"
    corpus = base / "alignment"
    protocol = json.loads((ROOT / "experiments/protocols" / f"{book}.json").read_bytes())
    excerpts = protocol["blind_excerpts"]
    tracks = {r["track"] + TRACK_OFFSETS[book]: r for r in json.loads((source / 'corpus.json').read_bytes())}
    chapters = book_chapters((source / BOOKS[book][3]).read_text(encoding="utf-8-sig"), book)
    if len({r["id"] for r in excerpts}) != 12 or len(excerpts) != 12:
        raise ValueError(f"Unexpected excerpt count for {book}")
    for track in sorted({r["track"] for r in excerpts}):
        record = tracks[track]
        path = source / "audio" / record["name"]
        if record["role"] != "holdout" or not valid(path, record):
            raise ValueError(f"Wrong chapter or source checksum for {book} {track}")
        compare_pcm(corpus / "decoded" / f"{track:02}.wav", SOURCE_RATE, decode("ffmpeg", path, SOURCE_RATE))
        low = decode("ffmpeg", path, ASR_RATE)
        chapter = clean(chapters[record["track"] - 1])
        for row in excerpts:
            if row["track"] != track:
                continue
            clip = corpus / "clips/cori" / row["id"]
            if row["text"] not in chapter or clip.with_suffix(".lab").read_text().strip() != row["text"]:
                raise ValueError(f"Reference transcript differs for {clip.name}")
            compare_pcm(clip.with_suffix(".wav"), ASR_RATE, low, row["offset_seconds"], row["duration"])
    print(f"{book}: 12 transcripts and cuts verified against source text and PCM", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book", choices=BOOKS)
    args = parser.parse_args()
    for edition in [args.book] if args.book else BOOKS:
        check(edition)
