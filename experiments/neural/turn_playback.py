#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze complete text-only readings with sentence boundaries before scoring."""

import argparse
import io
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.turn_data import panel
from experiments.neural.transition_playback import freeze, WORK, word_clock
from inference.cli import read_lexicon, stream_audio
from inference.playback.reading_stream import write
from inference.models.vocoder import STEP


def streamed(state, data, folder):
    folder.mkdir()
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    for key, (_, _, text, flags) in data.items():
        chunks, gains = [], []

        def trace(x, gain):
            chunks.append(x[0].cpu().numpy())
            gains.append(np.ones(x.shape[1]*STEP, np.float32) if gain is None else gain.cpu().numpy())

        audio = stream_audio(io.BytesIO(text.encode()), lex, state, trace=trace)
        write(audio, folder/(key+".wav"))
        frames = np.concatenate(chunks)
        if word_clock(frames)[-1]+1 != len(flags):
            raise ValueError("Word count changed in streaming")
        np.save(folder/(key+".npy"), frames)
        np.save(folder/(key+".gain.npy"), np.concatenate(gains))


def validation():
    return {f"{name}-{part[0][0]}": (name, part, text, flags)
            for name, part, text, flags in panel(False)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("models", type=Path, nargs="+")
    cli.add_argument("--stream", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir()
    data = validation()
    print(len(data), "passages", flush=True)
    for model in args.models:
        render = streamed if args.stream else freeze
        render(torch.load(model/"attention.pt", weights_only=True, map_location="cpu"),
               data, args.output/model.name)
        print("frozen", model, flush=True)
