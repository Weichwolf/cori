# SPDX-License-Identifier: GPL-3.0-only
"""Compare the UK alignment dictionary and reviewed readings on new sentences."""

import argparse
import io
from pathlib import Path

import numpy as np
from scipy.io import wavfile
import torch

from inference.cli import WORK, read_lexicon, stream_audio
from inference.frontend.reader_entries import READINGS
from inference.frontend.text import WORD
from inference.models.vocoder import RATE


TEXTS = (
    "She patented the device before the patent expired.",
    "The rural school has a mural on the wall.",
    "What is the plural of mouse?",
    "Each of the facets of the faceted stone caught the light.",
    "A rural railway station stood beyond the village.",
    "The neural network learned to read.",
    "The general arrived at the central station.",
    "A spiral staircase led into the cathedral.",
    "The moral of the story was clear.",
    "He wore a floral shirt and a coral necklace.",
    "The liberal candidate asked for mineral water.",
    "The viral infection required an oral treatment.",
    "The spectral figure seemed almost alive.",
    "She thought it immoral to keep the money.",
)


def render(folder):
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    old, explicit = {}, lex.copy()
    words = set(WORD.findall(" ".join(TEXTS).lower()))
    for word, (original, preferred) in READINGS.items():
        if word not in words or lex[word] != original:
            raise ValueError(f"Check prompt and dictionary for {word}")
        old[word] = original
        explicit[word] = preferred
    folder.mkdir(parents=True, exist_ok=True)
    for engine in ("hifigan-quote-timing", "vocos-anchor"):
        state = torch.load(WORK/"neural"/f"{engine}.pt", map_location="cpu", weights_only=True)
        baseline = dict(state, pronunciations={**(state.get("pronunciations") or {}), **old})
        for i, text in enumerate(TEXTS):
            def audio(entries, checkpoint):
                return b"".join(stream_audio(io.BytesIO(text.encode()), entries, checkpoint))

            before, after = audio(lex, baseline), audio(lex, state)
            if before == after or after != audio(explicit, state):
                raise ValueError(f"Unexpected render for {engine} on {text}")
            for label, pcm in (("before", before), ("after", after)):
                wavfile.write(folder/f"{engine}-{i}-{label}.wav", RATE, np.frombuffer(pcm, "<i2"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    torch.set_num_threads(1)
    render(parser.parse_args().folder)
