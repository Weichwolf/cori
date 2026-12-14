# SPDX-License-Identifier: GPL-3.0-only
"""Probe stronger excitation odds on new CPU prompts without fitting."""

import argparse
import io
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from experiments.evaluation.period_stream import Fragmented
from experiments.evaluation.voice_naturalness import matched
from inference.cli import WORK, read_lexicon, stream_audio
from inference.models.vocoder import RATE
from inference.readers import DEFAULT


TEXT = (
    "She was alone in the room, listening to the rain.",
    "Good morning, Anna. How are you feeling today?",
    "My name is Eleanor, and I live by the sea.",
    "“No,” she whispered, “please don't wake him.”",
)


def stronger(parent, amount):
    cfg = parent["excitation"]
    weights = dict(cfg["weights"])
    bias = weights["net.2.bias"].clone()
    bias[32:] += math.log(amount)
    return dict(parent, excitation=dict(cfg, weights={**weights, "net.2.bias": bias}))


def run(root, seed):
    if torch.cuda.is_available():
        raise ValueError("Use CUDA_VISIBLE_DEVICES='' for CPU playback")
    torch.set_num_threads(1)
    folder = root/"strength"
    folder.mkdir()
    air = torch.load(root/"air.pt", weights_only=True, map_location="cpu")
    models = dict(anchor=torch.load(WORK/"neural"/(DEFAULT+".pt"), map_location="cpu", weights_only=True),
                  air=air, double=stronger(air, 2), four=stronger(air, 4))
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    rng = random.Random(seed)
    key = []
    elapsed = dict.fromkeys(models, 0.)
    total = 0
    for i, text in enumerate(TEXT):
        waves = {}
        for name, reader in models.items():
            start = time.monotonic()
            raw = b"".join(stream_audio(io.BytesIO(text.encode()), lex, reader))
            elapsed[name] += time.monotonic()-start
            if name == "air" and raw != b"".join(stream_audio(Fragmented(text.encode()), lex, reader)):
                raise ValueError("Fragmentation changed samples")
            waves[name] = np.frombuffer(raw, "<i2")
        if len({len(v) for v in waves.values()}) != 1:
            raise ValueError("Inconsistent duration")
        total += len(waves["anchor"])/RATE
        key.append(matched(folder/str(i), waves, rng))
    print(total, elapsed, flush=True)
    (folder/"key.json").write_text(json.dumps(key))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--seed", type=int, required=True)
    run(**vars(cli.parse_args()))
