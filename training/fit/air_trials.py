#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure hop-period artifacts on text-only renders with and without pause decoding."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from inference.cli import WORK, frame_inputs, load_network, read_lexicon, vocoder
from inference.models.reading_air import blend, texture
from inference.models.vocoder import STEP


def measure(samples):
    """Report RMS, lag-one-hop correlation and energy at exact hop harmonics."""
    x = samples.astype(np.float64).reshape(-1, STEP)
    x -= x.mean()
    power = np.mean(x*x)+1e-20
    # Energy in the cycle-averaged signal equals power at all exact harmonics.
    periodic = np.mean(x.mean(0)**2)
    correlation = np.mean(x[1:]*x[:-1])/power
    return [10*np.log10(power), correlation, 10*np.log10(periodic/power+1e-20)]


@torch.inference_mode()
def trial(model, cases, lexicon):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_network(model).to(device)
    decoder = vocoder(device, model)
    for name, text in cases:
        x = frame_inputs(net, text, lexicon, model).to(device)
        mel = net(x, torch.ones(x.shape[:2], dtype=torch.bool, device=device))[0]
        layer = texture(net, text, x, mel)
        before = decoder(mel)
        after = blend(before, layer)
        outside = layer[1] == 0
        if not torch.equal(before[outside], after[outside]):
            raise ValueError("Decoder modified speech outside the pause envelope")
        silence = (x[0, :, 2] == 1).cpu().numpy()
        edges = np.flatnonzero(np.diff(np.pad(silence.astype(int), 1)))
        for a, b in edges.reshape(-1, 2):
            if b-a >= 28:
                region = slice((a+8)*STEP, (b-8)*STEP)
                yield dict(name=name, frame=int(a), length=int(b-a),
                           before=measure(before[0, region].cpu().numpy()),
                           after=measure(after[0, region].cpu().numpy()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.environ["PATH"] = str(ROOT/"local/bin")+os.pathsep+os.environ.get("PATH", "")
    torch.set_num_threads(2)
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if "air" not in state:
        parser.error("Expected a pause decoder checkpoint")
    lexicon = read_lexicon(WORK/"hard20/pronunciation.dict")
    modern = json.loads((ROOT/"experiments/protocols/modern-english.json").read_bytes())["cases"]
    chapter = [(p.name[:7], p.read_text()) for p in sorted((WORK/"hard20-wide/synth/cori").glob("06-*--python.lab"))]
    if len(chapter) != 32:
        parser.error("Missing development prompts")
    report = {}
    for label, cases in (("modern", modern), ("chapter", chapter)):
        rows = list(trial(state, cases, lexicon))
        report[label] = rows
        for field in ("before", "after"):
            print(label, len(rows), field, np.median([row[field] for row in rows], axis=0).round(3), flush=True)
    with args.output.open("x") as out:
        json.dump(report, out, indent=2)
