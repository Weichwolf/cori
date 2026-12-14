# SPDX-License-Identifier: GPL-3.0-only
"""Compare paired spectral fits after willows_score verifies each frozen render."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile


def summarize(root, panel):
    frozen = root/f"{panel}-frozen"
    files = json.loads((frozen/"frozen.json").read_bytes())["files"]
    scores = json.loads((root/f"{panel}-scored/scores.json").read_bytes())
    names = ["parent", "fixed-1071", "fixed-1072", "adaptive-1071", "adaptive-1072"]
    if scores["models"] != names:
        raise ValueError("Unexpected model order")
    for key in json.loads((frozen/"text.json").read_bytes()):
        for ext in (".npy", ".gain.npy"):
            if len({files[f"{name}/{key}{ext}"] for name in names}) != 1:
                raise ValueError(f"Controls changed for {key}")
        sizes = set()
        for name in names:
            rate, pcm = wavfile.read(frozen/name/f"{key}.wav")
            if np.max(np.abs(pcm.astype(float))) >= 32000:
                print("Possible limiting", name, key)
            sizes.add((rate, len(pcm)))
        if len(sizes) != 1:
            raise ValueError(f"PCM clock changed for {key}")
    rows = scores["results"]
    draws = np.random.default_rng(1071).integers(len(rows), size=(10000, len(rows)))
    print(panel, len(rows), "passages")
    for field in ("mel", "harmonicity", "pitch", "duration"):
        arrays = [np.array(row[field]) for row in rows]
        if field == "harmonicity":
            arrays = [abs(a[1:]-a[:1]) for a in arrays]
        pooled = np.concatenate(arrays, axis=1)
        means = np.stack([a.mean(1) for a in arrays])
        paired = means[:, 1:].reshape(-1, 2, 2).mean(2)-means[:, :1]
        interval = np.quantile(paired[draws].mean(1), [.025, .975], axis=0).T
        print(field, pooled.shape[1], "median", np.median(pooled, axis=1).round(4))
        print("fixed / adaptive mean change and 95% CI", np.c_[paired.mean(0), interval].round(4))
        if field == "mel":
            print("largest adaptive error", rows[means[:, 3:].mean(1).argmax()]["key"])
            for index in (paired[:, 1].argmin(), paired[:, 1].argmax()):
                print(rows[index]["key"], paired[index, 1])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    for panel in ("scarlet", "seacole"):
        summarize(args.root, panel)
