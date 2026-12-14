# SPDX-License-Identifier: GPL-3.0-only
"""Break down recorded and predicted quote pitch contrasts by adjacent reporting words."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.evaluation.turn_register import edges
from inference.models.reading_turn_register import CUES


def reporting(text, tokens):
    for a, b, c, entering in edges(text):
        words = set(tokens[a:b] if entering else tokens[b:c])
        first, second = [any(group & words for group in CUES[i:4:2]) for i in (0, 1)]
        label = "both" if first and second else "she" if first else "he" if second else "neither"
        yield b, label


def compare(root, folder):
    data = json.loads((root/"text.json").read_bytes())
    turns = json.loads((folder/"turns.json").read_bytes())
    groups = []
    for row in turns:
        _, _, text, tokens = data[row["key"]]
        groups.append(dict(reporting(text, tokens))[row["index"]])
    for group in sorted(set(groups)):
        values = np.array([np.array(r["jump"])*(1 if r["entering"] else -1)
                           for r, label in zip(turns, groups, strict=True) if label == group])
        print(group, len(values), "median contrast", np.median(values, 0).round(1),
              "MAE", abs(values[:, 1:]-values[:, :1]).mean(0).round(1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    compare(**vars(parser.parse_args()))
