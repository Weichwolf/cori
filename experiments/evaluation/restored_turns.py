# SPDX-License-Identifier: GPL-3.0-only
"""Compare corrected quote training to the previous model by passage and chapter."""

import argparse
import json
from pathlib import Path

import numpy as np


def contrasts(root):
    rng = np.random.default_rng(1111)
    for name in ("moving-pictures", "secret-agent", "scarlet-letter"):
        folder = root/(name+"-scored")
        scores = json.loads((folder/"scores.json").read_bytes())
        if scores["models"] != ["parent", "previous", "six", "seven"]:
            raise ValueError("Expected the four matched readers")
        turns = json.loads((folder/"turns.json").read_bytes())
        values = np.array([r["jump"] for r in turns])
        error = abs(values[:, 1:]-values[:, :1])
        delta = np.diff(error, axis=1)
        keys = np.array([r["key"] for r in turns])
        passages = np.unique(keys)
        means = np.stack([delta[keys == k].mean(0) for k in passages])
        tracks = np.array([k.partition("-")[0] for k in passages])
        chapters = np.stack([means[tracks == t].mean(0) for t in np.unique(tracks)])
        draws = rng.integers(len(means), size=(10000, len(means)))
        ci = np.quantile(means[draws].mean(1), [.025, .975], axis=0)
        print(name, len(keys), "switches", len(means), "passages", len(chapters), "chapters")
        print("paired MAE change vs preceding arm", np.vstack((means.mean(0), ci)).round(1))
        print("chapter means", chapters.mean(0).round(1), "improved", (chapters < 0).sum(0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    contrasts(parser.parse_args().root)
