# SPDX-License-Identifier: GPL-3.0-only
"""Compose and audition frozen Vocos texture heads on common text."""

import argparse
import json
from pathlib import Path
import random

import torch

from experiments.evaluation.voice_naturalness import PROMPTS, matched, render
from inference.cli import WORK, read_lexicon, vocoder
from inference.readers import DEFAULT


HEADS = {"plain": "48-0-1511", "patch": "96-0.5-1511", "repeat": "96-0.5-1512",
         "strong": "96-1.5-1511"}


@torch.inference_mode()
def prepare(root, seed):
    torch.set_num_threads(1)
    parent = torch.load(WORK/"neural"/(DEFAULT+".pt"), map_location="cpu", weights_only=True)
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    voices = {"anchor": vocoder("cuda", parent)}
    for label, name in HEADS.items():
        cfg = torch.load(root/"fit"/(name+".pt"), map_location="cpu", weights_only=True)
        state = dict(parent, vocos_input_adapter=cfg)
        torch.save(state, root/(label+".pt"))
        voices[label] = vocoder("cuda", state)
    rng = random.Random(seed)
    folder = root/"modern"
    folder.mkdir()
    key = []
    for i, text in enumerate(PROMPTS):
        key.append(matched(folder/str(i), render(text, lex, parent, voices), rng))
    (folder/"key.json").write_text(json.dumps(key))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    prepare(**vars(parser.parse_args()))
