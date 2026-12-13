#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Replay all acoustic decoders on one frozen set of text-only controls."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.cadence_data import sample, WORK
from experiments.neural.transition_playback import load_network, vocoder, write_pcm, RATE, blend, texture


@torch.inference_mode()
def replay(root, fits, seed, remainder, modes=("direct", "latent", "codes")):
    parent = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    decoder = vocoder("cuda", parent)
    panel = sample(False, remainder)
    for fit in fits:
        for mode in modes:
            path = fit/str(seed)/mode/"attention.pt"
            state = torch.load(path, weights_only=True, map_location="cpu")
            head = state.pop("acoustic")
            if head.get("clock", head["mode"]) != mode or head["seed"] != seed:
                raise ValueError("Unexpected decoder")
            net = load_network(dict(parent, acoustic=head)).cuda().eval()
            out = root/(fit.name+"-"+mode)
            out.mkdir()
            for key, (_, _, text, _) in panel.items():
                source = root/"inverted"
                for ext in (".npy", ".gain.npy"):
                    (out/(key+ext)).hardlink_to(source/(key+ext))
                controls = torch.from_numpy(np.load(out/(key+".npy")))[None]
                gain = torch.from_numpy(np.load(out/(key+".gain.npy"))).cuda()
                x = controls.cuda()
                mel = net(x, torch.ones(x.shape[:2], device="cuda", dtype=torch.bool))[0]
                wave = blend(decoder(mel), texture(net, text, controls, mel))[0]*gain
                write_pcm(wave.cpu().numpy(), out/(key+".wav"), RATE)
            print("frozen", out, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("fits", type=Path, nargs="+")
    cli.add_argument("--seed", type=int, default=718)
    cli.add_argument("--modes", nargs="+", default=["direct", "latent", "codes"])
    cli.add_argument("--remainder", action="store_true")
    torch.set_num_threads(1)
    args = cli.parse_args()
    replay(args.root, args.fits, args.seed, args.remainder, args.modes)
