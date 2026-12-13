# SPDX-License-Identifier: GPL-3.0-only
"""Calibrate Piper's global phone length scale against audited inventory speech."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

from experiments.evaluation.vits_panel import digest, pcm, piper_audio, write_alignment_wave
from inference.cli import WORK
from inference.frontend.text import WORD, chunks
from training.corpus.alignment_io import read_tier
from training.corpus.control_data import check
from training.corpus.realign_book import realign
from training.corpus.splits import VALID


LOW = 1.
HIGH = 1.25


def inventory_rows(inventory, per_book):
    rows = defaultdict(list)
    manifest = json.loads((inventory/"inventory.json").read_bytes())
    for row in manifest["train"]:
        track = row["track"]
        # The parent manifest records the original inventory ID for each cut.
        check(dict(id=row["clip"], track=track, role="inventory"))
        prefix = row["clip"]+"-"
        if track in VALID or not row["id"].startswith(prefix) or not row["id"][len(prefix):].isdigit():
            raise ValueError(f"Expected a cut from the fitting split: {row['id']}")
        rows[track//100].append(row)
    if not rows or min(map(len, rows.values())) < per_book:
        raise ValueError("Expected enough audited cuts in every book")
    return [r for book in sorted(rows) for r in rows[book][:per_book]]


def word_seconds(grid, labels):
    words = [(a, b, w) for a, b, w in read_tier(grid, "words") if w]
    if [word for _, _, word in words] != labels:
        return None
    return sum(b-a for a, b, _ in words)


def fit(inventory, model, output, per_book):
    rows = inventory_rows(inventory, per_book)
    outputs = output/"input"
    clips, transcripts = outputs/"clips", outputs/"synth/cori"
    clips.mkdir(parents=True)
    transcripts.mkdir(parents=True)
    texts = {row["id"]: row["text"] for row in rows}
    if len(texts) != len(rows):
        raise ValueError("Duplicate inventory cuts")
    settings = {}
    for name, scale in (("raw", LOW), ("slower", HIGH)):
        settings[name] = piper_audio(model, texts, output/name, scale)
    words = {key: WORD.findall(chunks(text)) for key, text in texts.items()}
    for row in rows:
        key = row["id"]
        source = inventory/"audio"/(key+".wav")
        if digest(source) != row["sha256"]:
            raise ValueError(f"Inventory WAV differs from its manifest: {key}")
        for name, path in (("original", source), ("raw", output/"raw"/source.name),
                           ("slower", output/"slower"/source.name)):
            write_alignment_wave(clips/f"{key}--{name}.wav", pcm(path))
        (transcripts/f"{key}.lab").write_text(" ".join(words[key])+"\n")
    (output/"frozen.json").write_text(json.dumps(dict(models=settings, texts=texts), indent=2)+"\n")

    aligned = output/"aligned"
    realign([outputs], WORK/"hard20/pronunciation.dict", aligned,
            WORK/"tooling/models/pretrained_models", {}, score=False)
    observations = []
    support = defaultdict(int)
    for row in rows:
        key = row["id"]
        seconds = {
            label: word_seconds(aligned/"grids"/f"{key}--{label}.TextGrid", words[key])
            for label in ("original", "raw", "slower")
        }
        if None in seconds.values() or seconds["slower"] <= seconds["raw"]:
            continue
        book = row["track"]//100
        support[book] += 1
        estimate = LOW+(HIGH-LOW)*(seconds["original"]-seconds["raw"])/(seconds["slower"]-seconds["raw"])
        observations.append(dict(id=key, book=book, seconds=seconds, scale=estimate))
    if any(support[row["track"]//100]*2 < per_book for row in rows):
        raise ValueError("Too few matched utterances in at least one inventory book")
    # Each book contributes equally even when a few alignments are unusable.
    book_scales = {book: statistics.median(r["scale"] for r in observations if r["book"] == book)
                   for book in support}
    scale = round(min(1.4, max(.85, statistics.median(book_scales.values()))), 3)
    report = dict(length_scale=scale, book_scales=book_scales, support=dict(support),
                  model_sha256=settings["raw"]["weights"], observations=observations)
    (output/"pacing.json").write_text(json.dumps(report, indent=2)+"\n")
    print(f"{scale:.3f} length scale across {len(observations)} matched inventory utterances")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inventory", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--per-book", type=int, default=6)
    args = cli.parse_args()
    if args.per_book < 1:
        cli.error("Expected a positive number of utterances per book")
    fit(args.inventory, args.model, args.output, args.per_book)
