# SPDX-License-Identifier: GPL-3.0-only
"""Measure centered word pitch in disjoint turns on shared reference support."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.evaluation.turn_register import readings, edges
from inference.models.reading_dialogue import quoted


def evaluate(root):
    scores, contours, roles = [], [], []
    for edition in ("moving-pictures", "secret-agent", "scarlet-letter"):
        out = root/f"{edition}-scored"
        results = json.loads((out/"scores.json").read_bytes())
        if results["models"] != ["hifi", "fast", "seven", "local", "semantic"]:
            raise ValueError("Unexpected reading order")
        scores.extend(results["results"])
        for key, text, tracks, _ in readings(root/f"{edition}-frozen", out):
            flags = quoted(text)[0]
            turns = {(left, right) for a, b, c, _ in edges(text) for left, right in ((a, b), (b, c))}
            for start, end in sorted(turns):
                common = [i for i in range(start, end) if all(len(t[i]) >= 2 for t in tracks)]
                if len(common) < 3:
                    continue
                f0 = np.array([[np.median(t[i]) for i in common] for t in tracks])
                diff = f0[1:]-f0[0]
                contours.append(abs(diff-diff.mean(1, keepdims=True)).mean(1))
                roles.append(bool(flags[start]))
    for field in ("mel", "pitch", "duration"):
        values = np.concatenate([row[field] for row in scores], axis=1)
        print(field, values.shape[1], np.median(values, axis=1).round(3))
    for role in (False, True):
        values = np.array(contours)[np.array(roles) == role]
        if len(values):
            print("quoted", role, len(values), values.mean(0).round(2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    evaluate(parser.parse_args().root)
