#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Locate punctuation-bounded inventory readings from The Wind in the Willows v5."""

import argparse
from functools import partial
from hashlib import file_digest
import json
from multiprocessing import get_context
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"sounds/speech"))
from corpus_split import WILLOWS_DEVELOPMENT, WILLOWS_OFFSET
from fetch_corpus import valid
from prepare_corpus import ASR_RATE, WORD, clean, decode, process_track

CHAPTERS = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII")
HEADINGS = re.compile(r'^('+"|".join(CHAPTERS)+r')\n\n[ A-Z".\x27]+\n\n+', re.MULTILINE)
ARCHIVE = "wind_willows_1306_librivox"


def sections(text):
    text = text.split("*** END OF THE PROJECT GUTENBERG", 1)[0]
    headings = list(HEADINGS.finditer(text))
    if tuple(h[1] for h in headings) != CHAPTERS:
        raise ValueError("Expected twelve consecutive chapter headings in Gutenberg 27805")
    ends = [h.start() for h in headings[1:]]+[len(text)]
    result = []
    for heading, end in zip(headings, ends, strict=True):
        body = re.sub(r"\[Illustration[^\]]*\]", "", text[heading.end():end])
        body = body.replace("“", '"').replace("”", '"').replace("—", ", ")
        result.append(body.strip())
    return result


def whisper_words(model, tasks):
    from faster_whisper import BatchedInferencePipeline, WhisperModel
    import numpy as np

    reader = BatchedInferencePipeline(
        model=WhisperModel(str(model), device="cuda", compute_type="float16", local_files_only=True))
    for row, _, source, output, ffmpeg, *_ in tasks:
        cache = output/"isolated-words"/f"{row['track']}.json"
        if cache.exists():
            continue
        raw = decode(ffmpeg, source/"audio"/row["name"], ASR_RATE)
        signal = np.frombuffer(raw, dtype="<i2").astype(np.float32)/32768
        # LibriVox recordings can be too quiet for the speech detector.
        # Adjust only the signal used to locate text, leaving source PCM intact.
        level = np.percentile(abs(signal[::16]), 97)
        if level <= 0:
            raise ValueError(f"No audible signal in {row['name']}")
        signal = np.clip(signal*(.15/level), -1, 1)
        # Search for quiet cut points near a fixed grid. All audio stays
        # covered even if the detector considers a chapter too quiet.
        boundaries = [0]
        frame = ASR_RATE//50
        for centre in range(25*ASR_RATE, len(signal)-ASR_RATE, 25*ASR_RATE):
            left = centre-ASR_RATE
            frames = signal[left:centre+ASR_RATE].reshape(-1, frame)
            quiet = np.argmin(np.mean(frames**2, axis=1))
            boundaries.append(left+(int(quiet)*frame)+frame//2)
        boundaries.append(len(signal))
        intervals = [dict(start=a/ASR_RATE, end=b/ASR_RATE)
                     for a, b in zip(boundaries, boundaries[1:])]
        parts, _ = reader.transcribe(signal,
                                     language="en", beam_size=1, word_timestamps=True,
                                     batch_size=16, clip_timestamps=intervals)
        words = []
        for part in parts:
            for word in part.words:
                tokens = WORD.findall(clean(word.word))
                for i, token in enumerate(tokens):
                    step = (word.end-word.start)/len(tokens)
                    words.append(dict(word=token, start=word.start+i*step,
                                      end=word.start+(i+1)*step))
        if len(words) < len(signal)/ASR_RATE/2:
            raise ValueError(f"Too few speech anchors in {row['name']}")
        tmp = cache.with_suffix(".tmp")
        tmp.write_text(json.dumps(words)+"\n")
        tmp.replace(cache)
        print(row["track"], len(words), "word timestamps", flush=True)


def prepare(source, output, recognizer, jobs, whisper=None):
    if (output/"clips.json").exists():
        raise FileExistsError(output/"clips.json")
    manifest = json.loads((source/"corpus.json").read_bytes())
    if (manifest["project"], manifest["reader"], manifest["archive"]) != ("7304", "92", ARCHIVE):
        raise ValueError("Expected the verified Cori Samuel edition")
    with (source/"book.txt").open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != manifest["text_sha256"]:
            raise ValueError("The book text does not match the source manifest")
    chapters = sections((source/"book.txt").read_text(encoding="utf-8-sig"))
    tracks = sorted(manifest["tracks"], key=lambda row: row["track"])
    if [r["track"] for r in tracks] != list(range(1, len(chapters)+1)):
        raise ValueError("Expected one recording for every chapter")
    tasks = []
    for row, text in zip(tracks, chapters, strict=True):
        track = row["track"]+WILLOWS_OFFSET
        expected = "development" if track in WILLOWS_DEVELOPMENT else "inventory"
        if row["role"] != expected:
            raise ValueError(f"Invalid split for track {track}")
        if expected == "inventory":
            if Path(row["name"]).name != row["name"] or not valid(source/"audio"/row["name"], row):
                raise ValueError(f"Unverified MP3 for track {track}")
            tasks.append((dict(row, track=track), text, source, output, "ffmpeg", recognizer, []))
    for folder in ("decoded", "isolated-words", "clips/cori"):
        (output/folder).mkdir(parents=True, exist_ok=True)
    if whisper is not None:
        whisper_words(whisper, tasks)
    chunk = partial(process_track, bounded=True)
    with get_context("spawn").Pool(jobs, maxtasksperchild=1) as pool:
        groups = pool.map(chunk, tasks, chunksize=1)
    if not all(groups):
        raise ValueError("Missing anchored clips in an inventory chapter")
    clips = [row for group in groups for row in group]
    with (output/"clips.json").open("x") as stream:
        json.dump(clips, stream, indent=2)
        stream.write("\n")
    print(f"Prepared {len(clips)} clips from {len(groups)} inventory chapters", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("recognizer", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--whisper-model", type=Path,
                     help="Optional local CTranslate2 model for GPU word timestamps")
    args = cli.parse_args()
    prepare(args.source, args.output, args.recognizer, args.jobs, args.whisper_model)
