#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare tag timing in the inventory and enable the existing contextual gap network."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK
from training.corpus.splits import VALID
from training.fit.reading_gaps import collect
from inference.models.reading_dialogue import attribution


@torch.inference_mode()
def probe(state, cases):
    """Use identical words and explicit quotes for both arms of each validation pair."""
    from inference.cli import frame_inputs, load_network, read_lexicon
    from inference.models.vocoder import RATE, STEP
    from experiments.neural.predicted_clock import word_clock
    net = load_network(state)
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    predicted = []
    for _, _, pair in cases:
        (left, mark), (right, end) = pair
        text = "“"+" ".join(left)+mark+"” "+" ".join(right)+end
        durations = []
        for enabled in (False, True):
            frames = frame_inputs(net, text, lex, dict(state, tag_gaps=enabled))[0].numpy()
            mask = (word_clock(frames) == len(left)-1) & (frames[:, 2] == state["vocab"]["#"])
            durations.append(round(mask.sum()*STEP*1000/RATE))
        predicted.append(durations)
    for (track, gap, _), pair in zip(cases, predicted, strict=True):
        print(track, gap, pair)
    actual = np.array([gap for _, gap, _ in cases])
    print("validation MAE", np.abs(np.asarray(predicted)-actual[:, None]).mean(0))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    stats = defaultdict(list)
    held = []
    for track, mark, _, gap, pair in collect(WORK/"four-books", contextual=True):
        if mark in ("?", "!"):
            if track in VALID and attribution(pair[1][0]):
                held.append((track, gap, pair))
            stats[track in VALID, mark, attribution(pair[1][0])].append(gap)
    for key, gaps in sorted(stats.items()):
        print(key, len(gaps), np.percentile(gaps, [10, 25, 50, 75, 90]))
    state = torch.load(WORK/"punctS/selected/attention.pt", weights_only=True, map_location="cpu")
    args.output.mkdir()
    torch.save(dict(state, tag_gaps=True), args.output/"attention.pt")
    probe(state, held)
