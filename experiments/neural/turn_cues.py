# SPDX-License-Identifier: GPL-3.0-only
"""Inspect quoted versus narrated pitch by pronouns on fitting chapters only."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.neural.word_label_trials import CENTS


def cues(root):
    controls, labels = [torch.load(root/name, weights_only=True) for name in ("controls.pt", "data.pt")]
    groups = {}
    for (_, name, units, q, x, base, offset), (track, flags, rows, clock, correction, target) in zip(
            controls, labels, strict=True):
        if track%5 in (2, 3):
            continue
        if (track != int(name.partition("-")[0]) or q != flags or not torch.equal(x, rows)
                or not torch.equal(base, clock) or not torch.equal(offset, correction)):
            raise ValueError("Mismatched labels")
        words = [word for unit in units for word in unit[4]]
        bounds = [0]+[i for i in range(1, len(q)) if q[i] != q[i-1]]+[len(q)]
        valid = (base[:, 3:] >= 2) & (target[..., 1] >= 2)
        for a, b, c in zip(bounds, bounds[1:], bounds[2:]):
            quote, narration = slice(a, b), slice(b, c)
            if q[b]:
                quote, narration = narration, quote
            pronouns = set(words[narration]) & {"he", "she"}
            if len(pronouns) != 1 or min(valid[s].sum() for s in (quote, narration)) < 2:
                continue
            diffs = []
            for y in (target[..., 0], base[:, 1:3]+offset[:, None]):
                medians = [y[s][valid[s]].quantile(.5) for s in (quote, narration)]
                diffs.append(float((medians[0]-medians[1])*CENTS))
            groups.setdefault((track//100, pronouns.pop()), []).append(diffs)
    for key in sorted(groups):
        print(key, len(groups[key]), np.median(groups[key], 0).round(1))
    for pronoun in ("he", "she"):
        data = np.array([d for (_, p), values in groups.items() if p == pronoun for d in values])
        print(pronoun, len(data), np.median(data, 0).round(1), (data > 0).mean(0).round(2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cues(cli.parse_args().folder)
