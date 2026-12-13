#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Separate acoustic prediction from duration prediction on every validation clause."""

import argparse
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from inference.cli import load_network
from training.corpus.clause_batches import load
from training.corpus.splits import VALID
from inference.frontend.lexical_stress import load as stress_positions


@torch.inference_mode()
def measure(net, inputs, mel, batches):
    totals = torch.zeros(5, device=inputs.device, dtype=torch.float64)
    for width, spans in sorted(batches.groups.items()):
        offsets = torch.arange(width, device=inputs.device)
        for batch in spans.split(max(1, 8192//int(width))):
            start, length = batch.unbind(1)
            valid = offsets < length[:, None]
            indices = (start[:, None]+offsets).masked_fill(~valid, 0)
            rows = inputs[indices].float().masked_fill(~valid[..., None], 0)
            predicted, _, pitch, voice, _ = net(rows[..., :-1], valid)
            hz = rows[..., -1]
            voiced = hz > 0
            error = (pitch/5-(hz.clamp_min(1)/194).log()).abs()*(1200/math.log(2))
            mel_error = (predicted-mel[indices]).abs().mean(-1)
            totals += torch.stack([(mel_error*valid).sum(), valid.sum(),
                                   (error*voiced).sum(), voiced.sum(),
                                   (((voice > 0) != voiced) & valid).sum()])
    spectral, frames, pitch, voiced, mistakes = totals.tolist()
    return dict(clauses=len(batches.choices), frames=int(frames), mel_mae=spectral/frames,
                voiced_pitch_mae_cents=pitch/voiced, voicing_error=mistakes/frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_args()
    w = args.work
    states = [torch.load(path, weights_only=True, map_location="cpu") for path in args.checkpoints]
    extra = any("accent" in state for state in states)
    positions = stress_positions(w/"hard20/stress.dict") if extra else None
    vocab, x, mel, _, validation = load(w/"control-all", w/"clause-units.json", "cuda", VALID,
                                       w/"mel22", positions)
    for path, state in zip(args.checkpoints, states):
        if state["vocab"] != vocab or state.get("stress") or state["kind"] != "reading":
            parser.error("Expected a compatible acoustic model without extra stress features")
        if "questions" in state:
            parser.error("Use question_trials.py for text-dependent question features")
        print(path, measure(load_network(state).cuda(), x, mel, validation), flush=True)
