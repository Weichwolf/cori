# SPDX-License-Identifier: GPL-3.0-only
"""Compare speech and decoder changes under the selected quotation timing."""

import argparse
from pathlib import Path

import torch

READERS = ("installed", "vocos", "upper", "anchor", "carry")


def prepare(parent, anchor, carry, folder):
    def load(path):
        return torch.load(path, weights_only=True, map_location="cpu")

    base = load(parent)
    timing = base["waveform_turns"]
    if not timing.get("continuous") or base.get("vocoder", "hifi") != "hifi":
        raise ValueError("Expected installed HiFi reader with continuous quote timing")
    adapted = load(anchor)
    dialogue = load(carry)
    if adapted["vocab"] != base["vocab"] or dialogue["vocab"] != base["vocab"]:
        raise ValueError("Incompatible phone vocabulary")
    for field in ("net", "vocos_projection"):
        torch.testing.assert_close(adapted[field], dialogue[field], rtol=0, atol=0)
    if not dialogue["word_accents"]["turn_register"]["carry"]:
        raise ValueError("Expected continuation pitch")
    upper = dict(adapted, vocoder="hifi")
    upper.pop("vocos_projection")
    for name, reader in zip(READERS, (base, dict(base, vocoder="vocos"), upper, adapted, dialogue),
                            strict=True):
        path = folder/name
        path.mkdir(parents=True, exist_ok=True)
        torch.save(dict(reader, waveform_turns=timing), path/"neural.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "anchor", "carry", "folder"):
        parser.add_argument(name, type=Path)
    prepare(**vars(parser.parse_args()))
