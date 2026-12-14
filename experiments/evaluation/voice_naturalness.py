# SPDX-License-Identifier: GPL-3.0-only
"""Separate decoder colour from acoustic prediction on matched Cori inputs."""

import argparse
import io
import json
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile
import torch

from experiments.evaluation.compare_vocoders import native_wave, open_big
from experiments.evaluation.listening_pairs import normalize_pcm
from experiments.neural.retime_freeze import panel, split
from experiments.neural.vocoder_reconstruction import load
from experiments.neural.vocos_harmonics import aligned_mel
from inference.cli import WORK, load_network, read_lexicon, stream_audio, vocoder
from inference.models.vocoder import RATE
from inference.models.vocos_decoder import ASSETS, move_centres
from inference.playback.reading_stream import pcm
from inference.readers import DEFAULT


PROMPTS = (
    'Her mother replied, “We can try again tomorrow.”',
    '“Keep walking,” her mother whispered. “Do not turn around. We are nearly home.”',
    'The snow lay over the garden, soft and still.',
    'I was only waiting for you to come home.',
    '“Oh, there you are,” she said with a smile.',
    'He took the silver spoon and stirred the tea.',
)


def matched(root, waves, rng=None):
    root.mkdir()
    labels = list(waves)
    if rng:
        rng.shuffle(labels)
    signals = [normalize_pcm(waves[k], RATE, k) for k in labels]
    scale = 30000/max(np.abs(w).max() for w in signals)
    for i, signal in enumerate(signals):
        wavfile.write(root/f"{i}.wav", RATE, np.rint(signal*scale).astype(np.int16))
    return labels


def render(text, lex, state, decoders):
    # Give every decoder the entire same Mel window, noise layer, level and pauses.
    waves, frozen = {}, []
    for name, decoder in decoders.items():
        observed = []

        def replay(mel, original, layer=None, *, gain=None):
            observed.append(mel.cpu())
            return pcm(mel, decoder, layer, gain=gain)

        with patch("inference.playback.reading_stream.pcm", replay):
            result = b"".join(stream_audio(io.BytesIO(text.encode()), lex, state))
        if not frozen:
            frozen = observed
        for a, b in zip(frozen, observed, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        waves[name] = np.frombuffer(result, dtype="<i2")
    if len({len(x) for x in waves.values()}) != 1:
        raise ValueError("Changed playback clock")
    return waves


def short_panel():
    return [(k, name, part) for k, name, part, _, _ in panel()
            if split(name) == 1 and 170 <= part[-1][1]-part[0][0] <= 550]


@torch.inference_mode()
def run(root, seed):
    root.mkdir(parents=True)
    torch.set_num_threads(1)
    state = torch.load(WORK/"neural"/(DEFAULT+".pt"), map_location="cpu", weights_only=True)
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    big, _ = open_big(ASSETS/"big8")

    def bigvgan(x):
        return native_wave(big, move_centres(x))

    bigvgan.context = 48
    decoders = dict(anchor=vocoder("cuda", state), hifi=vocoder("cuda"), big=bigvgan)
    rng = random.Random(seed)
    key = []
    for i, text in enumerate(PROMPTS):
        key.append(matched(root/str(i), render(text, lex, state, decoders), rng))
        print("frozen", i, flush=True)
    (root/"key.json").write_text(json.dumps(key))
    reader = load_network(state).cuda().eval()
    rows = short_panel()

    def samples(signal):
        return np.rint(signal.cpu().numpy().clip(-1, 1)*32000).astype(np.int16)

    for (name, clip, parts), (k, wave, mel) in zip(rows, load(rows), strict=True):
        if name != k:
            raise ValueError("Inventory key mismatch")
        predicted = aligned_mel(reader, state["vocab"], clip, parts, mel)[0]
        waves = {"source": samples(wave)}
        for label, x in (("measured", mel), ("predicted", predicted)):
            for model, decoder in decoders.items():
                waves[label+"-"+model] = samples(decoder(x[None])[0])
        matched(root/name, waves)
        print(name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    run(**vars(parser.parse_args()))
