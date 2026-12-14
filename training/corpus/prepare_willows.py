#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Locate punctuation-bounded inventory readings from the catalogue pilots."""

import argparse
from functools import partial
from hashlib import file_digest
import json
from multiprocessing import get_context
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.corpus.corpus_split import (
    CAROL_DEVELOPMENT, CAROL_OFFSET, PICTURES_DEVELOPMENT, PICTURES_OFFSET,
    SCARLET_LETTER_DEVELOPMENT, SCARLET_LETTER_OFFSET, SEACOLE_DEVELOPMENT, SEACOLE_OFFSET,
    SECRET_AGENT_DEVELOPMENT, SECRET_AGENT_OFFSET, WILLOWS_DEVELOPMENT, WILLOWS_OFFSET,
)
from training.corpus.fetch_corpus import valid
from training.corpus.prepare_corpus import ASR_RATE, WORD, clean, decode, process_track

CHAPTERS = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII")
HEADINGS = re.compile(r'^('+"|".join(CHAPTERS)+r')\n\n[ A-Z".\x27]+\n\n+', re.MULTILINE)
EDITIONS = {
    "carol": ("9239", "christmas_carol_7_1410_librivox", CAROL_OFFSET, CAROL_DEVELOPMENT, 5),
    "willows": ("7304", "wind_willows_1306_librivox", WILLOWS_OFFSET, WILLOWS_DEVELOPMENT, 12),
    "secret-agent": ("10425", "secretagent_1607_librivox", SECRET_AGENT_OFFSET, SECRET_AGENT_DEVELOPMENT, 15),
    "scarlet-letter": ("9288", "scarletletterver2_1501_librivox", SCARLET_LETTER_OFFSET,
                       SCARLET_LETTER_DEVELOPMENT, 27),
    "moving-pictures": ("2433", "mpgs_0903_cs", PICTURES_OFFSET, PICTURES_DEVELOPMENT, 25),
    "seacole": ("7967", "adventures_mrsseacole_1407_librivox", SEACOLE_OFFSET, SEACOLE_DEVELOPMENT, 19),
}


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


def secret_agent_sections(text):
    text = text.split("*** END OF THE PROJECT GUTENBERG", 1)[0]
    headings = list(re.finditer(r"^CHAPTER ([IVX]+)\n", text, re.MULTILINE))
    if tuple(h[1] for h in headings) != (*CHAPTERS, "XIII"):
        raise ValueError("Expected thirteen consecutive chapter headings in Gutenberg 974")
    ends = [h.start() for h in headings[1:]]+[len(text)]
    chapters = [text[h.end():end].strip().replace("“", '"').replace("”", '"').replace("—", ", ")
                for h, end in zip(headings, ends, strict=True)]
    # Archive sections 11–14 divide chapters XI and XII. The study
    # reserves both parts of each chapter.
    return chapters[:11]+[chapters[10], chapters[11], chapters[11], chapters[12]]


def scarlet_letter_sections(text):
    text = text.split("*** END OF THE PROJECT GUTENBERG", 1)[0]
    text = text.replace("—", ", ")
    headings = list(re.finditer(r"^([IVX]+)\.\n[A-Z][A-Z ’',-]+\n", text, re.MULTILINE))
    expected = (*CHAPTERS, "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX",
                "XXI", "XXII", "XXIII", "XXIV")
    if tuple(h[1] for h in headings) != expected:
        raise ValueError("Expected twenty-four consecutive chapter headings in Gutenberg 33")
    ends = [h.start() for h in headings[1:]]+[len(text)]
    chapters = [text[h.end():end].strip() for h, end in zip(headings, ends, strict=True)]
    # The preface is divided into three archive sections.
    introduction = text.split('INTRODUCTORY TO “THE SCARLET LETTER”', 1)[1].split("\nTHE SCARLET LETTER\n", 1)[0]
    return [introduction.strip()]*3+chapters


def seacole_sections(text):
    text = text.split("\nTHE END.\n", 1)[0]
    headings = list(re.finditer(r"^CHAPTER ([IVX]+)\.\n\n(?: {4}[^\n]+\n)+", text, re.MULTILINE))
    expected = (*CHAPTERS, "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX")
    if tuple(h[1] for h in headings) != expected:
        raise ValueError("Expected nineteen consecutive chapter headings in Gutenberg 23031")
    ends = [h.start() for h in headings[1:]]+[len(text)]
    chapters = []
    for heading, end in zip(headings, ends, strict=True):
        body = text[heading.end():end]
        body = re.sub(r"\[Illustration[^\]]*\]", "", body)
        chapters.append(body.replace("--", " — ").strip())
    return chapters


def picture_sections(text):
    body, end, _ = text.partition("\nTHE END\n")
    headings = list(re.finditer(r"^CHAPTER ([IVX]+)\n\n[^\n]+\n\n+", body, re.MULTILINE))
    expected = (*CHAPTERS, "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX",
                "XXI", "XXII", "XXIII", "XXIV", "XXV")
    if not end or tuple(h[1] for h in headings) != expected:
        raise ValueError("Expected 25 chapters and the end marker in Gutenberg 19171")
    stops = [h.start() for h in headings[1:]]+[len(body)]
    return [re.sub(r"-{2,}", " — ", body[h.end():stop]).strip()
            for h, stop in zip(headings, stops, strict=True)]


def carol_sections(text):
    body, end, _ = text.partition("*** END OF THE PROJECT GUTENBERG")
    headings = list(re.finditer(r"^STAVE ([IV]+): +[^\n]+$", body, re.MULTILINE))
    if not end or tuple(h[1] for h in headings) != CHAPTERS[:5]:
        raise ValueError("Expected five staves and the end marker in Gutenberg 46")
    stops = [h.start() for h in headings[1:]]+[len(body)]
    return [re.sub(r"-{2,}", " — ", body[h.end():stop]).strip()
            for h, stop in zip(headings, stops, strict=True)]


def edition_sections(text, edition):
    return {"carol": carol_sections, "moving-pictures": picture_sections, "willows": sections, "secret-agent": secret_agent_sections,
            "scarlet-letter": scarlet_letter_sections, "seacole": seacole_sections}[edition](text)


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


def prepare(source, output, recognizer, jobs, whisper=None, *, edition="willows"):
    project, archive, offset, development, count = EDITIONS[edition]
    if len(development) == count:
        raise ValueError("The complete edition is reserved for evaluation")
    if (output/"clips.json").exists():
        raise FileExistsError(output/"clips.json")
    manifest = json.loads((source/'corpus.json').read_bytes())
    if (manifest["project"], manifest["reader"], manifest["archive"]) != (project, "92", archive):
        raise ValueError("Expected the verified Cori Samuel edition")
    with (source/"book.txt").open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != manifest["text_sha256"]:
            raise ValueError("The book text does not match the source manifest")
    chapters = edition_sections((source/"book.txt").read_text(encoding="utf-8-sig"), edition)
    tracks = sorted(manifest["tracks"], key=lambda row: row["track"])
    if [r["track"] for r in tracks] != list(range(1, count+1)) or len(chapters) != count:
        raise ValueError("Expected every section of the selected edition")
    tasks = []
    for row, text in zip(tracks, chapters, strict=True):
        track = row["track"]+offset
        expected = "development" if track in development else "inventory"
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
    cli.add_argument("--edition", choices=EDITIONS, default="willows")
    cli.add_argument("--whisper-model", type=Path,
                     help="Optional local CTranslate2 model for GPU word timestamps")
    args = cli.parse_args()
    prepare(args.source, args.output, args.recognizer, args.jobs, args.whisper_model, edition=args.edition)
