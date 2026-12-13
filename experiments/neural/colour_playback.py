#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare active speech spectra and make original-first anonymous playback triples."""

import argparse
import json
from pathlib import Path
import random
import secrets
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK
from inference.models.vocoder import RATE, STEP, spectrum
from inference.playback.wav import write_pcm


def active(path):
    rate, raw = wavfile.read(path)
    if rate not in (RATE, RATE*2) or raw.ndim != 1 or raw.dtype != np.int16:
        raise ValueError("Expected mono PCM16 at 22.05 or 44.1 kHz")
    signal = raw.astype(np.float32)/32768
    if rate == 2*RATE:
        signal = resample_poly(signal, 1, 2)
    levels = np.pad(signal, (0, -len(signal)%STEP)).reshape(-1, STEP)
    power = (levels**2).mean(1)
    if not power.max():
        raise ValueError("Silent recording")
    keep = power > power.max()/1000
    normalized = signal/np.sqrt(power[keep].mean())
    mel = spectrum(torch.from_numpy(normalized))[:len(keep)][keep]
    return normalized, mel


def profile(mel):
    # Time-independent timbre diagnostics. Remove overall gain per passage.
    power = 10*torch.log10((2*mel).exp().mean(0))
    shape = power-power.mean()
    levels = torch.quantile(mel, torch.linspace(.05, .95, 19), dim=0)*8.68589
    return shape, levels-levels.mean()


def compare(source, folders, output, seed):
    files = sorted((source/"synth/cori").glob("06-*--python.lab"))
    if not files or len(folders) < 2:
        raise ValueError("Need development scripts and at least two readers")
    output.mkdir()
    rng = random.Random(seed)
    scores, key = {}, {}
    for file in files:
        name = file.name.split("--")[0]
        waves = []
        for folder in folders:
            wave, mel = active(folder/(name+".wav"))
            waves.append((wave, profile(mel)))
        reference, target = active(source/"clips"/(name+"--original.wav"))
        shape, levels = profile(target)
        scores[name] = {}
        for folder, (_, (p, q)) in zip(folders, waves, strict=True):
            scores[name][folder.name] = [(p-shape).abs().mean().item(), (q-levels).abs().mean().item()]
        order = rng.randrange(2)
        first, second = waves[order][0], waves[1-order][0]
        gap = np.zeros(RATE//2)
        write_pcm(np.concatenate([reference, gap, first, gap, second]), output/(name+".wav"), RATE)
        key[name] = folders[order].name
    (output/"key.json").write_text(json.dumps(dict(seed=seed, first=key), indent=2))
    (output/"scores.json").write_text(json.dumps(scores, indent=2))
    data = np.array([list(record.values()) for record in scores.values()])
    for i, folder in enumerate(folders):
        print(folder.name, "mean dB", data[:, i].mean(0).round(3),
              "wins", (data[:, i] < data[:, 0]).sum(0))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("folders", type=Path, nargs="+")
    cli.add_argument("--seed", type=int, default=secrets.randbits(64))
    args = cli.parse_args()
    torch.set_num_threads(1)
    compare(WORK/"hard20-wide", args.folders, args.output, args.seed)
