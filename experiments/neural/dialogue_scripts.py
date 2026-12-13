#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Restore quotes only on the existing chapter-six development scripts."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.fit.dialogue_trials import WORK, restore
from training.corpus.prepare_corpus import chapters, clean
from inference.frontend.text import WORD
from inference.models.reading_dialogue import quoted


def insert(text, flags, reopened=None):
    result, cursor, active = [], 0, False
    if reopened is None:
        reopened = [False]*len(flags)
    for token, flag, restart in zip(WORD.finditer(text), flags, reopened, strict=True):
        if active and flag and restart:
            bridge = text[cursor:token.start()]
            boundary = len(bridge.rstrip())
            result.extend([bridge[:boundary], "”", bridge[boundary:], "“", token.group()])
            cursor = token.end()
            continue
        if active and not flag:
            result.append("”")
        result.append(text[cursor:token.start()])
        if flag and not active:
            result.append("“")
        result.append(token.group())
        cursor = token.end()
        active = flag
    result.append(text[cursor:])
    if active:
        result.append("”")
    out = "".join(result)
    if clean(out) != text or quoted(out)[0] != flags:
        raise ValueError("Quote restoration changed a development transcript")
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    book = (WORK/"source/frankenstein-1818.txt").read_text(encoding="utf-8-sig")
    source = " ".join(chapters(book)[5].split())
    paths = sorted((WORK/"hard20-wide/synth/cori").glob("06-*--python.lab"))
    clips = [dict(id=p.name, text=p.read_text().strip()) for p in paths]
    if len(clips) != 32:
        cli.error("Expected 32 existing development scripts")
    args.output.mkdir()
    for clip, (name, flags) in zip(clips, restore(source, clips), strict=True):
        if any(flags):
            print(name, sum(flags))
        (args.output/name).write_text(insert(clip["text"], flags)+"\n")
