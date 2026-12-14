# SPDX-License-Identifier: GPL-3.0-only
"""Check pause behaviour with full and single-byte CPU input on unseen dialogue."""

import argparse
import io
from pathlib import Path

import torch

from inference.cli import WORK, read_lexicon, stream_audio


class Fragmented(io.BytesIO):
    def read1(self, size):
        return self.read(min(size, 1))


DIALOGUE = (
    '“My keys are still inside,” she said. “Call the caretaker.”',
    '“The train is late. We should take a bus. It leaves in ten minutes.”',
    '“Keep walking,” her mother whispered. “Do not turn around. We are nearly home.”',
)
CONTROLS = (
    '“No luck,” he said.\n\n“Try the other door.”',
    '“It is late,” she said. The screen went dark.',
    'The driver stopped. Nobody moved.',
)


def check(parent, folder):
    if torch.cuda.is_available():
        raise ValueError("Use CUDA_VISIBLE_DEVICES='' for this CPU comparison")
    torch.set_num_threads(1)
    lexicon = read_lexicon(WORK/"hard20/pronunciation.dict")
    baseline = {}
    for path in (parent, folder/"fixed.pt", folder/"context.pt", folder/"waveform.pt"):
        state = torch.load(path, weights_only=True, map_location="cpu")
        for i, text in enumerate(DIALOGUE+CONTROLS):
            audio = b"".join(stream_audio(io.BytesIO(text.encode()), lexicon, state))
            if path == parent:
                baseline[i] = audio
            if text in CONTROLS and audio != baseline[i]:
                raise ValueError(f"Unrelated speech changed on prompt {i}")
            if path != parent:
                split = b"".join(stream_audio(Fragmented(text.encode()), lexicon, state))
                print(path.name, i, len(audio)//2, len(split)//2, audio == split, flush=True)
                if "waveform_turns" in state and audio != split:
                    raise ValueError(f"Waveform edit changed with input fragmentation on prompt {i}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("folder", type=Path)
    check(**vars(parser.parse_args()))
