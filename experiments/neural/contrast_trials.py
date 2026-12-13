#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Learn unrounded onsets and separate final nasals in the neural reader."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.vowel_trials import WORK, VALID, load, read_lexicon, subset, fit, validation
from inference.models.reading_vowel import PlainStop, exclude_rounded


def nasals(lex, variants):
    changes = variants.copy()
    for word, canonical in lex.items():
        phones = variants.get(word, canonical)
        if word.endswith("ing") and phones[-2:] == ("ɪ", "n"):
            changes[word] = phones[:-1]+("ŋ",)
    return changes


def masks(state, output):
    for name, phone in (("masked", "#"), ("donor", "n")):
        (output/name).mkdir()
        torch.save(dict(state, coda_mask=phone), output/name/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir()
    state = torch.load(WORK/"seg-long/diction/attention.pt", map_location="cpu", weights_only=True)
    state["pronunciations"] = nasals(read_lexicon(WORK/"hard20/pronunciation.dict"),
                                   state["pronunciations"])
    (args.output/"nasals").mkdir()
    torch.save(state, args.output/"nasals/attention.pt")
    masks(state, args.output)
    data = load(WORK/"control-all", WORK/"clause-units.json", "cuda", VALID, WORK/"mel22",
                revise=exclude_rounded)
    if data[0] != state["vocab"]:
        raise ValueError("Incompatible vocabulary")
    selected = subset(data[1], PlainStop(state["vocab"]).cuda(), data[4])
    held = validation(data, selected)
    for seed in (411, 412):
        fit(state, data, held, args.output/f"plain{seed}", seed, 300, PlainStop, "plain_stop")
