#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Build a text-side decoder on an existing mixed-rate inventory voice."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from experiments.archive.book_cases import audit_bank
import experiments.archive.breath as breath
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.phrase_net import gather
import inference.models.reading_pause as reading_pause
from experiments.archive.speech import read_voice
from experiments.archive.train_phrase_gpu import fit


def build(corpus, source, output, jobs, epochs, search=None):
    audit_bank(source, read_voice(source), EXCLUDED)
    model = json.loads((source/"phrase-model.json").read_bytes())
    if "phrase_net" in model:
        raise ValueError("Expected an untrained decoder source")
    tracks, x, y = gather(corpus, source, jobs)
    print(len(x), "words", int(np.isfinite(y[:, 1]).sum()), "voiced")
    model["phrase_net"] = fit(tracks, x, y, epochs)
    model.update(sustain_clock_ms=55, word_clock=.45, sustain_interior=True,
                 local_gate_weight=.5, interior_ms=14, pitch_span=1.3, selection_pitch=.45)
    model["reading_pause"] = reading_pause.fit(list(reading_pause.observations(corpus, model)))
    model["breath"] = breath.train(corpus)
    if search:
        from experiments.archive.search_decoder import PARAMETERS
        params = json.loads(search.read_bytes())["params"]
        if set(params) != set(PARAMETERS) or any(
                not low <= params[key] <= high for key, (low, _, high) in PARAMETERS.items()):
            raise ValueError("Decoder settings outside the search range")
        model.update(params)
    output.mkdir()
    shutil.copytree(source/"units", output/"units")
    for name in ('bank.json', "prosody.json", "pronunciation.dict", "stress.dict"):
        shutil.copyfile(source/name, output/name)
    (output/"phrase-model.json").write_text(json.dumps(model, sort_keys=True, ensure_ascii=False,
                                                        separators=(",", ":")))
    print(audit_bank(output, read_voice(output), EXCLUDED))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "source", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--jobs", type=int, default=5)
    cli.add_argument("--epochs", type=int, default=32)
    cli.add_argument("--search", type=Path)
    args = cli.parse_args()
    build(args.corpus, args.source, args.output, args.jobs, args.epochs, args.search)
