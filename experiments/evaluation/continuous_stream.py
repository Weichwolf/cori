# SPDX-License-Identifier: GPL-3.0-only
"""Check fragment independence and exact CPU audio outside continuous speech."""

import argparse
import io
from pathlib import Path
import time

import numpy as np
from scipy.io import wavfile
import torch

from experiments.evaluation.period_stream import Fragmented, CONTROLS, DIALOGUE
from inference.cli import WORK, read_lexicon, stream_audio
from inference.models.vocoder import RATE


PROMPTS = ('“The front door is open. I thought you had locked it. Please check again.”',
           '“Please stay. I shall only be a minute.”',
           '“We have one more stop. Then we can walk home.”')
PROTECTED = CONTROLS+(DIALOGUE[0], '“No, thanks.” “Are you sure?”',
                     '"Wait here." "I cannot."',
                     '“Listen! Where are you going?”', '“I can wait.\n\n“Please hurry.”')


def verify(parent, root):
    if torch.cuda.is_available():
        raise ValueError("Run with CUDA_VISIBLE_DEVICES=''")
    torch.set_num_threads(1)
    lexicon = read_lexicon(WORK/"hard20/pronunciation.dict")
    baseline = {}
    for name in ("baseline", "fixed", "context", "quiet"):
        model = parent if name == "baseline" else root/name/"neural.pt"
        state = torch.load(model, weights_only=True, map_location="cpu")
        folder = root/"cpu"/name
        folder.mkdir(parents=True, exist_ok=True)
        elapsed = samples = 0
        for i, prompt in enumerate(PROMPTS+PROTECTED):
            start = time.monotonic()
            pcm = b"".join(stream_audio(io.BytesIO(prompt.encode()), lexicon, state))
            elapsed += time.monotonic()-start
            samples += len(pcm)//2
            if name == "baseline":
                baseline[i] = pcm
            elif (pcm == baseline[i]) != (prompt in PROTECTED):
                raise ValueError(f"Unexpected edit scope on {name} prompt {i}")
            if name == "quiet":
                split = b"".join(stream_audio(Fragmented(prompt.encode()), lexicon, state))
                if pcm != split:
                    raise ValueError(f"Input fragmentation changed prompt {i}")
            if prompt in PROMPTS:
                wavfile.write(folder/f"{i}.wav", RATE, np.frombuffer(pcm, "<i2"))
        print(name, round(elapsed, 2), round(samples/RATE, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("root", type=Path)
    verify(**vars(parser.parse_args()))
