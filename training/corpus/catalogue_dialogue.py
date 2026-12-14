# SPDX-License-Identifier: GPL-3.0-only
"""Recover speech roles at inventory cut points without altering the alignment files."""

import argparse
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import re

from inference.models.reading_dialogue import quoted
from training.corpus.control_data import check
from training.corpus.prepare_corpus import ASR_RATE, WORD, clean, spans
from training.corpus.prepare_willows import EDITIONS, edition_sections


def window(source, start, text):
    """Recover straight quote state from the start of each printed paragraph."""
    if source[start:start+len(text)] != text:
        raise ValueError("Cut no longer matches printed text")
    prefix = re.split(r"\n[ \t]*\n", source[:start])[-1]
    lines = re.split(r"(\n[ \t]*\n)", text)
    if prefix.count('"') % 2:
        lines[0] = '"'+lines[0]
    for i in range(0, len(lines), 2):
        # A cut extends to just before the next word, possibly including
        # the opening quote of the next speech. Rebuild the trailing state.
        line = lines[i].rstrip(' "')
        lines[i] = line+('"' if line.count('"') % 2 else "")
    restored = "".join(lines).strip()
    if WORD.findall(restored) != WORD.findall(text) or quoted(restored)[1]:
        raise ValueError("Invalid recovered dialogue")
    return restored


def paragraph_states(source):
    """Index paragraph-local speech flags by the printed start of each word."""
    states = {}
    for block in re.finditer(r"(?s)(.+?)(?:\n[ \t]*\n|\Z)", source):
        for word in WORD.finditer(block[1]):
            states[block.start()+word.start()] = bool(block[1][:word.start()].count('"') % 2)
    return states


def recover(source, inventory, edition):
    project, _, offset, reserved, count = EDITIONS[edition]
    path = Path(__file__).resolve().parents[2]/"experiments/protocols"/f"{edition}-development.json"
    protocol = json.loads(path.read_bytes())
    raw = (source/"book.txt").read_bytes()
    if protocol["project"] != project or sha256(raw).hexdigest() != protocol["text_sha256"]:
        raise ValueError("Expected the pinned book edition")
    book = edition_sections(raw.decode("utf-8-sig").replace("\r\n", "\n"), edition)
    rows = json.loads((inventory/"clips.json").read_bytes())
    for row in rows:
        check(row)
    expected = set(range(offset+1, offset+count+1))-reserved
    if {row["track"] for row in rows} != expected:
        raise ValueError("Expected all inventory chapters")
    changed = total = 0
    for track, group in groupby(rows, key=lambda r: r["track"]):
        chapter = book[track-offset-1]
        canonical = clean(chapter)
        states = paragraph_states(canonical)
        heard = json.loads((inventory/"isolated-words"/f"{track}.json").read_bytes())
        cuts = spans(chapter, heard, bounded=True, with_offset=True)
        for row, (start, end, text, _, position) in zip(group, cuts, strict=True):
            first, last = round(start*ASR_RATE), round(end*ASR_RATE)
            if (row["text"], row["offset_seconds"], row["duration"]) != (
                    text, first/ASR_RATE, (last-first)/ASR_RATE):
                raise ValueError("Different inventory cut")
            row["text"] = window(canonical, position, text)
            expected_flags = [states[position+w.start()] for w in WORD.finditer(text)]
            result = row["text"]
            observed = [bool(result[:w.start()].count('"') % 2) for w in WORD.finditer(result)]
            if observed != expected_flags:
                raise ValueError(f"Quote mismatch in {row['id']}")
            old, new = quoted(text)[0], quoted(result)[0]
            changed += sum(a != b for a, b in zip(old, new, strict=True))
            total += len(old)
    print(len(rows), "clips", total, "words", changed, "changed quote flags")
    (inventory/"dialogue.json").write_text(json.dumps(rows, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--edition", required=True, choices=("moving-pictures", "seacole", "secret-agent"))
    recover(**vars(parser.parse_args()))
