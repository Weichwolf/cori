# SPDX-License-Identifier: GPL-3.0-only
"""Blind CPU listening comparisons and streamed playback for the long Vocos run."""

import argparse
import io
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from experiments.evaluation.period_stream import Fragmented
from experiments.evaluation.voice_naturalness import matched
from experiments.neural.vocos_long import PARENT
from inference.cli import WORK, read_lexicon, stream_audio
from inference.models.vocoder import RATE

PROMPTS = (
    'Her mother replied, “We can try again tomorrow.”',
    '“Keep walking,” her mother whispered. “Do not turn around. We are nearly home.”',
    'The last of the sunlight had faded from the fields.',
    'Is that really what you wanted me to say?',
    'When the lift doors opened, the little girl was still holding my hand.',
    'At half past eight, a message appeared on my phone. The train had been cancelled.',
)


def compare(output, checkpoints, seed):
    if torch.cuda.is_available():
        raise ValueError("Use CUDA_VISIBLE_DEVICES='' to measure CPU playback")
    torch.set_num_threads(1)
    rng = random.Random(seed)
    output.mkdir()
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    readers = {p.stem: torch.load(p, weights_only=True, map_location="cpu") for p in [PARENT, *checkpoints]}
    if len(readers) != len(checkpoints)+1:
        raise ValueError("Duplicate checkpoint names")
    elapsed = dict.fromkeys(readers, 0.)
    keys = []
    duration = 0
    for state in readers.values():
        b"".join(stream_audio(io.BytesIO(b"Wait."), lex, state))
    for i, text in enumerate(PROMPTS):
        signals = {}
        for name, state in readers.items():
            start = time.monotonic()
            raw = b"".join(stream_audio(io.BytesIO(text.encode()), lex, state))
            elapsed[name] += time.monotonic()-start
            if i == 1 and raw != b"".join(stream_audio(Fragmented(text.encode()), lex, state)):
                raise ValueError("Fragmented playback changed samples")
            signals[name] = np.frombuffer(raw, "<i2")
        if len(set(map(len, signals.values()))) != 1:
            raise ValueError("Changed sentence duration")
        duration += len(signals[PARENT.stem])/RATE
        keys.append(matched(output/str(i), signals, rng))
    (output/"key.json").write_text(json.dumps(keys, indent=2))
    print(duration, elapsed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("checkpoints", type=Path, nargs="+")
    cli.add_argument("--seed", type=int, default=1717)
    compare(**vars(cli.parse_args()))
