# SPDX-License-Identifier: GPL-3.0-only
"""Attach frozen period heads to the installed reader for streaming comparisons."""

import argparse
from pathlib import Path

import torch


def package(parent, heads, output):
    def load(path):
        return torch.load(path, weights_only=True, map_location="cpu")

    reader = load(parent)
    if "turns" in reader or "waveform_turns" in reader or "paragraphs" not in reader:
        raise ValueError("Expected a paragraph-aware reader without sentence adjustments")
    for label in ("fixed", "context", "quiet"):
        config = load(heads/("fixed.pt" if label == "fixed" else "context.pt"))["turns"]
        if not config.get("quoted_periods"):
            raise ValueError("Expected quoted period weights")
        config = dict(config, continuous=True, quiet=label == "quiet")
        folder = output/label
        folder.mkdir(exist_ok=True, parents=True)
        torch.save(dict(reader, waveform_turns=config), folder/"neural.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "heads", "output"):
        parser.add_argument(name, type=Path)
    package(**vars(parser.parse_args()))
