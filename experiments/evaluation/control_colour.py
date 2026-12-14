# SPDX-License-Identifier: GPL-3.0-only
"""Diagnose control effects on inventory speech at fixed phone durations."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.evaluation.voice_detail import measures
from experiments.evaluation.voice_naturalness import matched, short_panel
from experiments.neural.vocoder_reconstruction import load
from experiments.neural.vocos_harmonics import aligned_controls
from inference.cli import WORK, load_network, vocoder
from inference.readers import DEFAULT


@torch.inference_mode()
def run(root):
    root.mkdir()
    torch.set_num_threads(1)
    state = torch.load(WORK/"neural"/(DEFAULT+".pt"), weights_only=True, map_location="cpu")
    reader = load_network(state).cuda().eval()
    decoder = vocoder("cuda", state)
    panel = short_panel()
    scores = []
    for (key, clip, parts), (k, wave, mel) in zip(panel, load(panel), strict=True):
        if key != k:
            raise ValueError("Inventory key mismatch")
        x, valid, target = aligned_controls(state["vocab"], clip, parts, mel)
        predicted, _, pitch, voice, energy = reader(x, valid)
        prob = voice.sigmoid()
        tone, voiced, power = target.unbind(-1)
        # Measured F0 is undefined outside voiced frames. Keep the model there.
        hz_control = torch.where(voiced.bool(), tone, pitch)
        controls = dict(pitch=(hz_control*prob, prob, energy),
                        voice=(pitch*voiced, voiced, energy),
                        energy=(pitch*prob, prob, power),
                        all=(tone, voiced, power))
        waves = dict(original=wave, measured=decoder(mel[None])[0], predicted=decoder(predicted)[0])
        for label, values in controls.items():
            acoustic = reader(x, valid, torch.stack(values, -1), force_teacher=True)[0]
            waves[label] = decoder(acoustic)[0]
        signals = {name: np.rint(value.cpu().numpy().clip(-1, 1)*32000).astype(np.int16) for name, value in waves.items()}
        scores.append(measures(list(signals.values())))
        matched(root/str(key), signals)
    for name, row in zip(signals, np.mean(scores, 0), strict=True):
        print(name, row.round(3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    run(cli.parse_args().root)
