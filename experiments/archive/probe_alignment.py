#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare two Guide alignments on three text-only Frankenstein development cases."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from scipy.io import wavfile

from training.corpus.corpus import ROOT, book_path, inspect_book, run
from experiments.archive.bank import RATE
from inference.frontend.text import WORD
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.midi_speech import note_messages, performance, play_notes
from training.corpus.realign_book import extend, realign
from experiments.archive.speech import PRELUDE, Voice, compile_voice, direct_render, prepare_lexicon, read_voice, to_midi

WORK = ROOT / "local/cori-speech"
GUIDE = book_path(WORK, "guide-to-men")
CASES = ("06-0091", "06-0047", "06-0062")
VARIANTS = ("stock", "enriched")


def align(output, dictionary):
    inputs = output / "inputs/cori"
    inputs.mkdir(parents=True)
    words = set()
    for row in json.loads((GUIDE / "alignment/clips.json").read_bytes()):
        if row["role"] != "inventory":
            continue
        if row["track"] in EXCLUDED:
            raise ValueError(f"Reserved track in alignment: {row['id']}")
        label = re.sub(r"\[illustration\]", " ", row["text"])
        label = re.sub(r"--+|[\[\]]", " ", label)
        words.update(w for w in WORD.findall(label) if w.isalpha())
        name = row["id"]
        (inputs / f"{name}.lab").write_text(label + "\n")
        (inputs / f"{name}.wav").symlink_to(GUIDE / "alignment/clips/cori" / f"{name}.wav")

    def mfa(*args):
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        subprocess.run(["mfa", *args], env=env, check=True)

    enriched = extend(dictionary, words, output, mfa, {})
    mfa("align", inputs.parent, enriched, "english_mfa", output / "output",
        "--single_speaker", "--num_jobs", "2", "--temporary_directory", output / "work", "--clean")


def build(directory, grids, dictionary):
    corpus = directory / "corpus"
    bank = directory / "bank"
    run('training.corpus.merge_inventory', corpus, "--book", "guide", GUIDE / "alignment", grids)
    expected = json.loads((ROOT / "experiments/protocols/isolated-inventory.json").read_bytes())
    if len(json.loads((corpus / "clips.json").read_bytes())) != expected["guide-to-men"]["aligned_clips"]:
        raise ValueError("Alignment variants must cover the same inventory")
    run('experiments.archive.build_bank', corpus, corpus / "textgrids", bank, "--budget", "30000000")
    shutil.copyfile(dictionary, bank / "pronunciation.dict")
    run('experiments.archive.train_prosody', corpus, corpus / "textgrids", bank / "prosody.json")


def render(directory, variant, texts, run_dir):
    bank = read_voice(directory)
    tracks = {u["track"] for u in bank["units"]} | set(bank["prosody"]["training_tracks"])
    if not tracks or tracks & EXCLUDED or not tracks <= set(range(101, 113)):
        raise ValueError("Unexpected source track in Guide bank")
    lexicon = prepare_lexicon(" ".join(texts.values()), directory / "pronunciation.dict", "english_uk_mfa")
    voice = Voice(bank, lexicon)
    playback = json.loads((directory / 'bank.json').read_bytes())
    for ident, text in texts.items():
        score = compile_voice(text, voice, directory)
        name = f"{ident}--{variant}"
        mid = run_dir / f"{name}.mid"
        path = run_dir / "clips" / f"{name}.wav"
        to_midi(score, mid)
        replay = performance(mid, playback, PRELUDE)
        if replay != play_notes(note_messages(score), playback):
            raise ValueError(f"MIDI serialization changed {name}")
        direct_render(directory, replay, path, -1)
        repeat = run_dir / "replay.wav"
        direct_render(directory, performance(mid, playback, PRELUDE), repeat, -1)
        if repeat.read_bytes() != path.read_bytes():
            raise ValueError(f"Unstable CPU playback for {name}")
        repeat.unlink()
        print(name, len(score["events"]), "notes", flush=True)


def evaluate(root, dictionary, models):
    corpus = WORK / "alignment"
    texts = {name: (corpus / "clips/cori" / f"{name}.lab").read_text().strip() for name in CASES}
    run_dir = root / "development"
    (run_dir / "clips").mkdir(parents=True)
    (run_dir / "synth/cori").mkdir(parents=True)
    for variant in VARIANTS:
        render(root / variant / "bank", variant, texts, run_dir)

    # Only after both banks' MIDI and playback have been frozen.
    rows = {r["id"]: r for r in json.loads((corpus / "clips.json").read_bytes())}
    rate, source = wavfile.read(corpus / "decoded/06.wav", mmap=True)
    for ident, text in texts.items():
        row = rows[ident]
        if rate != RATE or row["track"] != 6 or row["role"] != "holdout" or row["text"] != text:
            raise ValueError(f"Development source mismatch for {ident}")
        first = round(row["offset_seconds"] * RATE)
        last = first + round(row["duration"] * RATE)
        wavfile.write(run_dir / "clips" / f"{ident}--original.wav", RATE, source[first:last])
        (run_dir / "synth/cori" / f"{ident}--text.lab").write_text(text.replace("\n", " ") + "\n")
    realign([run_dir], dictionary, root / "comparison", models, {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("align", "build", "evaluate"))
    args = parser.parse_args()
    models = Path(os.environ["MFA_ROOT_DIR"]) / "pretrained_models"
    dictionary = models / "dictionary/english_uk_mfa.dict"
    root = ROOT / "local/guide-probe"
    lexicon = ROOT / "local/guide-lexicon"
    previous = json.loads((ROOT / "experiments/protocols/inventory.json").read_bytes())
    approved = json.loads((ROOT / "experiments/protocols/isolated-inventory.json").read_bytes())
    report, _, _ = inspect_book(WORK, "guide-to-men", previous["guide"])
    if report != approved["guide-to-men"]:
        raise ValueError("Guide inventory changed")
    if args.stage == "align":
        align(lexicon, dictionary)
    elif args.stage == "build":
        build(root / "stock", GUIDE / "textgrids/inventory", dictionary)
        build(root / "enriched", lexicon / "output", dictionary)
    else:
        evaluate(root, dictionary, models)


if __name__ == "__main__":
    main()
