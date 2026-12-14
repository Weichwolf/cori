# SPDX-License-Identifier: GPL-3.0-only
"""Time CPU speech on fresh prose and shuffle active-level matched readings."""

import argparse
import io
import json
from pathlib import Path
import secrets
import time

import numpy as np
from scipy.io import wavfile
import torch

from experiments.evaluation.listening_pairs import normalize
from experiments.neural.reader_comparison import READERS
from inference.cli import WORK, read_lexicon, stream_audio
from inference.models.vocoder import RATE


TEXTS = (
    "The lift stopped between floors. For a moment the only sound was the hum of the emergency light.",
    "On Thursday morning, a cyclist found a small blue suitcase beneath the railway bridge.",
    '“I thought you had gone,” she whispered. “Why are you still here?”',
    '“That is my seat,” he said. “I booked it last week.”',
    '“We made it!” cried the little girl. “Look at the sea!”',
    "If you leave the parcel with reception, please ask for a receipt.",
)


def render(root):
    if torch.cuda.is_available():
        raise ValueError("Run on CPU with CUDA_VISIBLE_DEVICES=''")
    torch.set_num_threads(1)
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    for name in READERS:
        folder = root/name
        state = torch.load(folder/"neural.pt", weights_only=True, map_location="cpu")
        samples = elapsed = peak = 0
        for i, text in enumerate(TEXTS):
            start = time.monotonic()
            pcm = b"".join(stream_audio(io.BytesIO(text.encode()), lex, state))
            elapsed += time.monotonic()-start
            x = np.frombuffer(pcm, "<i2")
            peak = max(peak, int(abs(x.astype(float)).max()))
            samples += len(x)
            wavfile.write(folder/f"{i}.wav", RATE, x)
        print(name, round(elapsed, 2), round(samples/RATE, 2), round(elapsed*RATE/samples, 3), peak,
              flush=True)
    blind = root/"blind"
    blind.mkdir()
    key = []
    for i, text in enumerate(TEXTS):
        labels = ["installed", "anchor", "carry" if "“" in text else "vocos"]
        secrets.SystemRandom().shuffle(labels)
        waves = [normalize(root/name/f"{i}.wav") for name in labels]
        scale = 30000/max(abs(w).max() for w in waves)
        for j, wave in enumerate(waves):
            wavfile.write(blind/f"{i}-{j}.wav", RATE, np.rint(wave*scale).astype(np.int16))
        key.append(labels)
    (blind/"key.json").write_text(json.dumps(key))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    render(parser.parse_args().root)
