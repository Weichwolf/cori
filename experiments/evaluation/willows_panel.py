#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze catalogue development passages using only the published book text."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.corpus.prepare_willows import EDITIONS, edition_sections
from experiments.neural.turn_playback import retimed, streamed
from inference.frontend.text import WORD, chunks


def paragraphs(chapter):
    return [" ".join(text.split()) for text in re.split(r"\n[ \t]*\n+", chapter) if text.strip()]


def panel(book, edition="willows", protocol_path=None):
    raw = book.read_bytes()
    path = protocol_path or ROOT/"experiments/protocols"/f"{edition}-development.json"
    protocol = json.loads(path.read_bytes())
    project, _, offset, development, _ = EDITIONS[edition]
    if protocol["project"] != project or sha256(raw).hexdigest() != protocol["text_sha256"]:
        raise ValueError("Expected the pinned edition of the book")
    chapters = edition_sections(raw.decode("utf-8-sig").replace("\r\n", "\n"), edition)
    data = {}
    for n, selected in protocol["sections"].items():
        track = int(n)+offset
        if track not in development:
            raise ValueError("Expected a reserved development section")
        text_blocks = paragraphs(chapters[int(n)-1])
        for i in selected:
            text = text_blocks[i]
            words = WORD.findall(chunks(text))
            data[f"{track}-{i:03}"] = (track, i, text, words)
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("book", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--edition", choices=EDITIONS, default="willows")
    cli.add_argument("--protocol", type=Path, help="Use a predeclared development panel")
    cli.add_argument("--vocoder", choices=("vocos", "hifi", "checkpoint"), default="vocos")
    cli.add_argument("--model", action="append", nargs=2, metavar=("LABEL", "CHECKPOINT"),
                     required=True)
    cli.add_argument("--retime", nargs=3, metavar=("LABEL", "SPEECH", "PAUSES"),
                     help="Add a reader that edits the pauses of a frozen reader")
    args = cli.parse_args()
    names = [name for name, _ in args.model]
    if args.retime:
        name, speech, pauses = args.retime
        if speech not in names or pauses not in names:
            cli.error("Retiming requires two rendered model labels")
        names.append(name)
    if len(set(names)) != len(names) or not all(re.fullmatch(r"[a-z0-9-]+", name) for name in names):
        cli.error("Model labels must be distinct lowercase identifiers")
    torch.set_num_threads(1)
    data = panel(args.book, args.edition, args.protocol)
    args.output.mkdir()
    (args.output/"text.json").write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")
    models, silence = {}, {}
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        for name, path in args.model:
            raw = Path(path).read_bytes()
            models[name] = sha256(raw).hexdigest()
            state = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
            if args.vocoder != "checkpoint":
                state["vocoder"] = args.vocoder
            silence[name] = state["vocab"]["#"]
            streamed(state, data, args.output/name)
    derived = {}
    if args.retime:
        name, speech, pauses = args.retime
        if silence[speech] != silence[pauses]:
            raise ValueError("Retiming requires the same silence phone ID")
        retimed(args.output, data, name, speech, pauses, silence[speech])
        recipe = dict(method="pcm-gap-crossfade-v1", speech=speech, pauses=pauses,
                      speech_sha256=models[speech], pauses_sha256=models[pauses])
        derived[name] = recipe
        models[name] = sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    files = [args.output/"text.json", *sorted(p for name in names for p in (args.output/name).iterdir())]
    manifest = {str(p.relative_to(args.output)): sha256(p.read_bytes()).hexdigest() for p in files}
    (args.output/"frozen.json").write_text(
        json.dumps(dict(vocoder=args.vocoder, models=models, derived=derived, files=manifest),
                   indent=2)+"\n")
    print("Frozen", len(data), "passages and", len(names), "readers", flush=True)
