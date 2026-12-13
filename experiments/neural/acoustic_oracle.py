#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Inventory-only vocoder analysis of reconstruction versus inferred residuals."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.acoustic_trials import Acoustic, lookup, nearest, split
from inference.models.vocoder import Vocoder, RATE, spectrum
from inference.playback.wav import write_pcm


@torch.inference_mode()
def render(cache, models, output):
    data = torch.load(cache, weights_only=True, map_location="cpu")
    for name in data["names"]:
        split(name)
    spans = torch.cat(list(data["groups"][0].values()))
    spans = spans[(spans[:, 1] >= 200) & (spans[:, 1] <= 640)]
    selected = torch.randperm(len(spans), generator=torch.Generator().manual_seed(721))[:64]
    nets = []
    for mode in ("direct", "latent", "codes"):
        cfg = torch.load(models/mode/"attention.pt", map_location="cpu", weights_only=True)["acoustic"]
        net = Acoustic(data["hidden"].size(1), mode, cfg["width"])
        net.load_state_dict(cfg["weights"])
        nets.append(net.cuda().eval())
    decoder = Vocoder("cuda")
    output.mkdir()
    errors = []
    for i, (start, size) in enumerate(spans[selected].tolist()):
        h, x, y = (data[k][None, start:start+size].float().cuda() for k in ("hidden", "mel", "target"))
        basis, centres = nets[-1].basis, nets[-1].centres
        z = (y-x) @ basis.T
        recon = lookup(nearest(z, centres), centres)
        valid = torch.ones(1, size, dtype=torch.bool, device="cuda")
        variants = [y, x, x+z @ basis, x+recon @ basis]+[n(h, x, valid) for n in nets]
        audio = decoder(torch.cat(variants))
        measured = spectrum(audio)[:, :size]
        active = y[0].amax(-1) > -4.5
        error = measured[:, active]-y[:, active]
        errors.append((error-error.mean((1, 2), keepdim=True)).abs().mean((1, 2)).cpu().numpy())
        if i < 3:
            for name, wave in zip(("target", "parent", "continuous", "quantized",
                                   "direct", "latent", "codes"), audio, strict=True):
                write_pcm(wave.cpu().numpy(), output/f"{i}-{name}.wav", RATE)
    print(len(errors), "target parent continuous quantized direct latent codes")
    print(np.mean(errors, axis=0).round(5))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("models", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    render(args.cache, args.models, args.output)
