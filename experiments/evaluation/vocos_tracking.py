# SPDX-License-Identifier: GPL-3.0-only
"""Measure agreement of free text pitch controls with Vocos output before gap edits."""

import argparse
import io
from pathlib import Path

import numpy as np
import torch

from experiments.evaluation.vocos_long import PROMPTS
from experiments.neural.inflection_ceiling import track
from experiments.neural.vocos_long import PARENT
from inference.cli import WORK, read_lexicon, stream_audio
from inference.models.vocoder import RATE, STEP
from inference.vocos_controls import Capture, render


def check(state, lex):
    hz, prob, measured = [], [], []
    for text in PROMPTS:
        capture = Capture()
        raw = b"".join(stream_audio(io.BytesIO(text.encode()), lex, state, capture=capture))
        data = dict(rate=RATE, hop=STEP, synthesis=state, windows=capture.windows,
                    edits=capture.edits, quiet=state["waveform_turns"].get("quiet", False))
        if raw != render(data):
            raise ValueError("Acoustic replay changed samples")
        for part in capture.windows:
            samples = render(dict(data, windows=[part], edits=[]))
            times = (np.arange(part["hz"].size(1))+.5)*STEP/RATE
            hz.append(part["hz"][0].numpy())
            prob.append(part["voicing"][0].numpy())
            measured.append(track(np.frombuffer(samples, "<i2"), RATE, times, 485))
    return np.stack([np.concatenate(arrays) for arrays in (hz, prob, measured)])


def run(checkpoints):
    if torch.cuda.is_available():
        raise ValueError("Use CUDA_VISIBLE_DEVICES='' for CPU replay")
    torch.set_num_threads(1)
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    paths = [PARENT, *checkpoints]
    results = [check(torch.load(path, map_location="cpu", weights_only=True), lex) for path in paths]
    valid = np.logical_and.reduce([(prob >= .8) & (actual > 0) for _, prob, actual in results])
    print("Shared voiced frames", valid.sum(), "of", len(valid))
    for path, (predicted, prob, actual) in zip(paths, results, strict=True):
        cents = 1200*np.log2(actual[valid]/predicted[valid])
        print(path.stem, "median and P90 cents", np.quantile(abs(cents), [.5, .9]).round(2),
              "voiced detections", np.sum((prob >= .8) & (actual > 0)), "of", np.sum(prob >= .8))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoints", type=Path, nargs="+")
    run(**vars(cli.parse_args()))
