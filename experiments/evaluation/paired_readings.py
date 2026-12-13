#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare passage medians from one joint alignment, resampling entire passages."""

import argparse
import json
from pathlib import Path

import numpy as np


def paired(rows, baseline):
    variants = {}
    for key, metrics in rows.items():
        case, model = key.split("--")
        variants.setdefault(model, {})[case] = metrics
    keys = sorted(variants[baseline])
    sample = np.random.default_rng(320).integers(len(keys), size=(10000, len(keys)))
    summary = {}
    for model, scores in variants.items():
        if model == baseline:
            continue
        if sorted(scores) != keys:
            raise ValueError("Mismatched development cases")
        result = {}
        for field in ("median_mel_spectral_distance_db", "median_voiced_pitch_error_cents"):
            delta = np.array([scores[k][field]-variants[baseline][k][field] for k in keys])
            result[field] = dict(improved=int((delta < 0).sum()), total=len(delta),
                                 mean_change=float(delta.mean()),
                                 interval=np.percentile(delta[sample].mean(1), [2.5, 97.5]).tolist())
        summary[model] = result
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("alignment", type=Path)
    cli.add_argument("baseline")
    args = cli.parse_args()
    path = args.alignment/"audit/result/comparison.json"
    print(json.dumps(paired(json.loads(path.read_bytes()), args.baseline), indent=2))
