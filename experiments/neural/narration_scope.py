#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare the same quote across full text and real streaming input chunks."""

import argparse
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.style_data import WORK, dialogue_records
from inference.models.reading_dialogue import quoted
from inference.models.reading_narration import inputs, predict
from inference.models.reading_style import UNITS
from inference.playback.reading_stream import sentences


def chunks(text):
    inside = False
    for chunk in sentences(io.BytesIO(text.encode()), tag_gaps=True, inverted=True, layout=True, paragraphs=True):
        yield chunk, inside
        _, inside = quoted(chunk, inside)


def counts(text, inside=False):
    rows, x = inputs(text, inside, semantic=False)
    return np.array([len(rows), int(x[:, 15].sum()), int(x[:, 16].sum())]) if rows else np.zeros(3, int)


def delivery(pieces, config):
    values = []
    for text, inside in pieces:
        _, outputs = predict(text, config, inside)
        values.extend(outputs.clip(-1, 1)*UNITS)
    return np.array(values)


def run(args):
    for held in (False, True):
        panel = dialogue_records(WORK/"dash-joins", held)
        full = sum(counts(text) for _, _, text, _ in panel.values())
        stream = sum(counts(chunk, inside) for _, _, text, _ in panel.values() for chunk, inside in chunks(text))
        print("held" if held else "training", "quote/left/right", full, stream)
    cases = json.loads(args.prompts.read_bytes())["cases"]
    for mode in ("sentence", "verb", "past", "context"):
        path = args.models/mode/"attention.pt"
        config = torch.load(path, weights_only=True, map_location="cpu")["style"]["narration"]
        for a, b in zip(cases[:12:2], cases[1:12:2]):
            values = []
            for stream in (False, True):
                x, y = [delivery(chunks(t) if stream else [(t, False)], config) for _, t in (a, b)]
                if x.shape != (1, 5) or y.shape != x.shape:
                    raise ValueError("Expected one quotation per prompt")
                values.append((y-x)[0, :4].round(3))
            print(mode, a[0], b[0], *values, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models", type=Path)
    cli.add_argument("--prompts", type=Path, default=Path("experiments/protocols/modern-narration.json"))
    torch.set_num_threads(1)
    run(cli.parse_args())
