#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Match a tuned reader's sentence pitch span to the parent on inventory audio."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK, load_network
from training.corpus.splits import VALID
from experiments.neural.willows_trials import features


@torch.inference_mode()
def spans(state, batches):
    model = load_network(state).cuda().eval()
    del model.prominence
    values = []
    quantiles = torch.tensor([.1, .9], device="cuda")
    for inputs, ids in batches:
        valid = ids >= 0
        rows = inputs[ids].float().masked_fill(~valid[..., None], 0)
        pitch, _ = model(rows[..., :-1], valid, pitch_only=True)
        voiced = valid & (rows[..., -1] > 0)
        keep = voiced.sum(1) >= 24
        packed = pitch[keep].masked_fill(~voiced[keep], torch.nan)
        if packed.numel():
            interval = torch.nanquantile(packed, quantiles, dim=1).diff(dim=0)[0]
            values.append(interval.cpu())
    if not values:
        raise ValueError("No voiced spans in the sampled inventory")
    return torch.cat(values)


def calibrate(output, inventory, models):
    torch.set_num_threads(1)
    torch.manual_seed(597)
    rng = np.random.default_rng(597)
    parent = torch.load(WORK/"neural/neural.pt", weights_only=True, map_location="cpu")
    old, new = features(WORK/"dash-joins", parent, VALID), features(inventory, parent, None, "secret-agent")
    batches = []
    for i in range(120):
        source = new if i%4 == 0 else old
        batches.append((source[0], source[2].sample(4096, rng)))
    anchor = spans(parent, batches)
    output.mkdir()
    for path in models:
        state = torch.load(path, weights_only=True, map_location="cpu")
        fitted = spans(state, batches)
        keep = (anchor > .1) & (fitted > .1)
        if not keep.any():
            raise ValueError("No voiced span support for calibration")
        gain = float((anchor[keep]/fitted[keep]).median())
        folder = output/path.parent.name
        folder.mkdir()
        state["pitch_gain"] *= gain
        state["corpus_range_gain"] = gain
        torch.save(state, folder/"neural.pt")
        print(path.parent.name, int(keep.sum()), "sentences", round(gain, 6),
              "applied gain", float(state["pitch_gain"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("inventory", type=Path)
    cli.add_argument("models", type=Path, nargs="+")
    args = cli.parse_args()
    calibrate(args.output, args.inventory, args.models)
