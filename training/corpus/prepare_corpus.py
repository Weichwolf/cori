#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Find verified book text for short clips from the Cori Samuel recording."""

import argparse
from multiprocessing import get_context
from difflib import SequenceMatcher
from functools import lru_cache
import json
from pathlib import Path
import re
import subprocess
import unicodedata
import wave

from vosk import KaldiRecognizer, Model, SetLogLevel

from training.corpus.corpus_split import TRACK_OFFSETS, source_role
from training.corpus.fetch_corpus import BOOKS

SOURCE_RATE = 44100
ASR_RATE = 16000
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
HEADINGS = re.compile(r"^(?:PREFACE\.|LETTER [IVX]+\.|CHAPTER [IVX]+\.|WALTON, _in continuation_\.)$",
                      re.MULTILINE)
END_MATTER = re.compile(r"^END OF VOL\. [IVX]+\..*?^(?=CHAPTER [IVX]+\.)",
                        re.MULTILINE | re.DOTALL)
GUIDE_TITLES = (
    "FOREWORD", "BACHELORS", "TRUE LOVE--HOW TO KNOW IT", "BLONDES",
    "WHAT EVERY WOMAN WONDERS", "BRIDES", "DIVORCES", "WIDOWS", "WIDOWERS",
    "SECOND MARRIAGES", "WOMAN--AND HER INFINITE VARIETY", "MAXIMS OF CLEOPATRA",
)


def clean(text):
    text = text.replace("’", "'").replace("æ", "ae").replace("œ", "oe").replace("_", "")
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def chapters(book):
    end = re.search(r"\*\*\* END OF THE PROJECT GUTENBERG", book)
    if end:
        book = book[:end.start()]
    book = END_MATTER.sub("", book)
    headings = list(HEADINGS.finditer(book))
    if len(headings) != 29:
        raise ValueError(f"Expected 29 chapter headings, found {len(headings)}")
    stop = [match.start() for match in headings[1:]] + [len(book)]
    return [book[match.end():end].strip() for match, end in zip(headings, stop, strict=True)]


def split_at(text, pattern, count):
    headings = list(re.finditer(pattern,text,re.MULTILINE))
    if len(headings)!=count:
        raise ValueError(f"Expected {count} chapter headings, found {len(headings)}")
    stops = [match.start() for match in headings[1:]]+[len(text)]
    return [text[match.start():end].strip() for match,end in zip(headings,stops,strict=True)]


def book_chapters(book, edition):
    if edition=="frankenstein":
        return chapters(book)
    start = re.search(r"^\*\*\* START OF THE PROJECT GUTENBERG[^\n]*\n",book,re.MULTILINE)
    stop = re.search(r"^\*\*\* END OF THE PROJECT GUTENBERG",book,re.MULTILINE)
    text = book[start.end() if start else 0:stop.start() if stop else len(book)]
    if edition=="black-beauty":
        return split_at(text,r"^\d{2} [^\n]+$",49)
    if edition=="guide-to-men":
        titles = "|".join(re.escape(title) for title in GUIDE_TITLES)
        return split_at(text,rf"^(?:{titles})$",12)
    parts = re.split(r"^BOOK (?:ONE|TWO)$",text,flags=re.MULTILINE)
    if len(parts)!=3:
        raise ValueError("Expected both book headings in The War of the Worlds")
    pattern = r"^[IVXL]+\.\n[^\n]+$"
    return split_at(parts[1],pattern,17)+split_at(parts[2],pattern,10)


def decode(ffmpeg, path, rate):
    return subprocess.check_output([ffmpeg, "-nostdin", "-v", "error", "-i", str(path),
                                    "-f", "s16le", "-ar", str(rate), "-ac", "1", "-"],
                                   timeout=360)


def word_times(model, audio):
    engine = KaldiRecognizer(model, ASR_RATE)
    engine.SetWords(True)
    words = []
    for offset in range(0, len(audio), 16000):
        if engine.AcceptWaveform(audio[offset:offset + 16000]):
            words.extend(json.loads(engine.Result()).get("result", ()))
    words.extend(json.loads(engine.FinalResult()).get("result", ()))
    return words


@lru_cache(maxsize=1)
def recognizer(path):
    SetLogLevel(-1)
    return Model(str(path))


def spans(text, heard, *, bounded=False, with_offset=False):
    """Use ASR only to locate passages whose transcript is supported by the book."""
    canonical = clean(text)
    printed = list(WORD.finditer(canonical))
    expected = [word.group() for word in printed]
    observed = [word["word"] for word in heard]
    edges = set()
    if bounded:
        from inference.frontend.lexicon import TITLE_PERIOD
        # Mask abbreviation periods without moving offsets in the transcript.
        marked = TITLE_PERIOD.sub(r"\1 ", canonical)
        for i, word in enumerate(printed):
            stop = printed[i+1].start() if i+1 < len(printed) else len(marked)
            if re.search(r"[.!?;:]", marked[word.end():stop]):
                edges.add(i+1)
    matches = {}
    matcher = SequenceMatcher(None, expected, observed, autojunk=False)
    for first, second, count in matcher.get_matching_blocks():
        if count >= 2:
            matches.update((first + step, second + step) for step in range(count))
    anchors = sorted(matches)
    index = 0
    while index < len(anchors) - 1:
        left = anchors[index]
        if bounded and left != 0 and left not in edges:
            index += 1
            continue
        heard_left = matches[left]
        begin = heard[heard_left]["start"]
        lookahead = index + 1
        best = None
        while lookahead < len(anchors):
            right = anchors[lookahead]
            heard_right = matches[right]
            duration = heard[heard_right]["end"] - begin
            if duration > 16:
                break
            count = right - left + 1
            observed_count = heard_right - heard_left + 1
            shared = lookahead - index + 1
            coverage = shared / max(count, observed_count)
            if duration >= 2.0 and coverage >= (0.90 if bounded else 0.79) and (
                    not bounded or right+1 in edges):
                end = heard[heard_right]["end"]
                following = (heard[heard_right + 1]["start"]
                             if heard_right + 1 < len(heard) else end + 0.28)
                pause = min(0.55, max(0.0, following - end))
                phrase_end = printed[right + 1].start() if right + 1 < len(printed) else len(canonical)
                punctuation = bool(re.search(r"[.!?;:]", canonical[printed[right].end():phrase_end]))
                score = (1.8 * pause + 0.38 * punctuation + 0.6 * coverage
                         - 0.0025 * (duration - 10) ** 2)
                if best is None or score > best[0]:
                    best = score, lookahead, end, coverage, phrase_end
            lookahead += 1
        if best is None:
            index += 1
            continue
        _, after, end, coverage, phrase_end = best
        heard_right = matches[anchors[after]]
        before = heard[heard_left - 1]["end"] if heard_left else 0
        following = heard[heard_right + 1]["start"] if heard_right + 1 < len(heard) else end + .12
        lead = max(0, min(.075, (begin - before) / 2))
        trail = max(0, min(.075, (following - end) / 2))
        written = canonical[printed[left].start():phrase_end].strip()
        span = (begin - lead, end + trail, written, coverage)
        yield (*span, printed[left].start()) if with_offset else span
        index = after + 1


def export_wav(path, pcm, rate):
    with wave.open(str(path), "wb") as destination:
        destination.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        destination.writeframes(pcm)


def process_track(task, *, bounded=False):
    row, text, source, destination, ffmpeg, recognizer_model, locked = task
    prefix = f"{row['track']:02}"
    path = source / "audio" / row["name"]
    cached = destination / "isolated-words" / f"{prefix}.json"
    low_rate = decode(ffmpeg, path, ASR_RATE)
    if locked:
        canonical = clean(text)
        if any(r["text"] not in canonical or r["role"] != "holdout" for r in locked):
            raise ValueError(f"Frozen excerpt does not match chapter {prefix}")
        heard = []
    elif cached.exists():
        heard = json.loads(cached.read_text())
    else:
        heard = word_times(recognizer(recognizer_model),low_rate)
        cached.write_text(json.dumps(heard) + "\n")
    full_rate = decode(ffmpeg, path, SOURCE_RATE)
    export_wav(destination / "decoded" / f"{prefix}.wav", full_rate, SOURCE_RATE)
    result = list(locked)
    for index, (start, stop, transcript, coverage) in enumerate(spans(text, heard, bounded=bounded)):
        name = f"{prefix}-{index:04}"
        first, last = round(start * ASR_RATE), round(stop * ASR_RATE)
        result.append({"id": name, "track": row["track"], "role": row["role"],
                       "offset_seconds": first / ASR_RATE, "duration": (last-first) / ASR_RATE,
                       "anchor_coverage": round(coverage, 4), "text": transcript})
    clip = destination / "clips" / "cori"
    for entry in result:
        name = entry["id"]
        first = round(entry["offset_seconds"] * ASR_RATE)
        last = first + round(entry["duration"] * ASR_RATE)
        if not 0 <= first < last <= len(low_rate) // 2:
            raise ValueError(f"Invalid audio bounds for {name}")
        export_wav(clip / f"{name}.wav", low_rate[2*first:2*last], ASR_RATE)
        (clip / f"{name}.lab").write_text(entry["text"] + "\n")
    print(f"{prefix} {row['role']}: {len(result)} clips, "
          f"{sum(item['duration'] for item in result):.1f} seconds", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--recognizer", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--tracks", type=int, nargs="+")
    parser.add_argument("--book", choices=BOOKS, default="frankenstein")
    args = parser.parse_args()
    filename = BOOKS[args.book][3]
    book = book_chapters((args.source/filename).read_text(encoding="utf-8-sig"),args.book)
    manifest = json.loads((args.source / 'corpus.json').read_text())
    for name in ("decoded", "isolated-words", "clips/cori"):
        (args.output / name).mkdir(parents=True, exist_ok=True)
    shift = TRACK_OFFSETS[args.book]
    protocol = Path(__file__).resolve().parents[2] / "experiments/protocols" / f"{args.book}.json"
    locked = json.loads(protocol.read_bytes())["blind_excerpts"]
    # Reclassify cached catalogues created before secondary tracks were reserved.
    tasks = [({**row, "track": row["track"] + shift, "role": source_role(args.book, row["track"])},
              book[row["track"]-1],args.source,
              args.output,args.ffmpeg,args.recognizer,
              [item for item in locked if item["track"] == row["track"] + shift])
             for row in manifest if not args.tracks or row["track"] in args.tracks]
    # Kaldi recognition depends on previous tracks in the same process.
    with get_context("spawn").Pool(args.jobs, maxtasksperchild=1) as pool:
        records = [item for clips in pool.map(process_track, tasks, chunksize=1) for item in clips]
    if not records:
        raise ValueError("No portions could be anchored against the published text")
    with (args.output / "clips.json").open("w") as output:
        json.dump(records, output, indent=2)
        output.write("\n")
    print(f"Prepared {len(records)} clips", flush=True)


if __name__ == "__main__":
    main()
