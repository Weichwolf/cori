# SPDX-License-Identifier: GPL-3.0-only
"""Pair a reading network with an independently selected phone duration predictor."""

import argparse
from pathlib import Path

import torch

from reading_net import PhoneTiming


def combine(acoustic, timing):
    if acoustic["kind"] != "reading" or timing["kind"] != "reading":
        raise ValueError("Expected two reading checkpoints")
    for field in ("vocab", "width", "stress", "clauses"):
        if acoustic.get(field, False) != timing.get(field, False):
            raise ValueError(f"Incompatible {field}")
    clock = PhoneTiming(len(timing["vocab"])+1, timing["width"], timing.get("stress", False))
    source = timing.get("timing", timing["net"])
    clock.load_state_dict({key:source[key] for key in clock.state_dict()})
    result = dict(acoustic, timing=clock.state_dict())
    for field in ("pronunciations", "gaps", "gap_marks", "gap_seed", "breaks",
                  "break_threshold", "break_seconds"):
        result.pop(field, None)
        if field in timing:
            result[field] = timing[field]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("acoustic", "timing", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    model = combine(*(torch.load(path, map_location="cpu", weights_only=True)
                      for path in (args.acoustic, args.timing)))
    args.output.mkdir()
    torch.save(model, args.output/("attention.pt" if model["attention"] else "local.pt"))
    print(sum(v.numel() for v in model["timing"].values()), "timing parameters")
