# SPDX-License-Identifier: GPL-3.0-only
"""Check predicted controls on aligned internal validation units with no teacher inputs."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.evaluation.voice_detail import measures
from experiments.evaluation.voice_naturalness import matched
from experiments.neural.vocos_long import PARENT, digest
from inference.cli import load_network, vocoder


def contour(pitch, hz, energy, power):
    voiced = hz > 0
    error = (pitch/5-(hz.clamp_min(1)/194).log())*(1200/np.log(2))
    pairs = voiced[1:] & voiced[:-1]
    return torch.stack((error[voiced].abs().median(), error.diff().abs()[pairs].median(),
                        (energy-power).abs()[voiced].mean(), pitch[voiced].std(),
                        power[voiced].std(), energy[voiced].std()))


@torch.inference_mode()
def compare(cache, output, checkpoints):
    torch.set_num_threads(1)
    output.mkdir()
    data = torch.load(cache, weights_only=True, map_location="cpu", mmap=True)
    if data["parent"] != digest():
        raise ValueError("Parent changed")
    models = {}
    for path in (PARENT, *checkpoints):
        state = torch.load(path, weights_only=True, map_location="cpu")
        if path == PARENT:
            decoder = vocoder("cuda", state)
        net = load_network(state).cuda().eval()
        del net.prominence
        models[path.stem] = net
    if len(models) != 1+len(checkpoints):
        raise ValueError("Duplicate checkpoint labels")
    controls, acoustics = [], []
    for index, (start, n) in enumerate(data["dev"]):
        rows = data["rows"][start:start+n].float().cuda()
        target = data["targets"][start:start+n].float().cuda()
        hz = rows[:, -1]
        if (hz > 0).sum() < 12:
            continue
        power = (target.logsumexp(-1)-1)/2
        x = rows[None, :, :-1]
        valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        results = {key: net(x, valid) for key, net in models.items()}
        controls.append(torch.stack([contour(p[0], hz, e[0], power) for _, _, p, _, e in results.values()]))
        if index % 10 or n < 120:
            continue
        waves = {"measured": decoder(target[None])[0]}
        waves.update({key: decoder(value[0])[0] for key, value in results.items()})
        signals = {k: np.rint(w.cpu().numpy().clip(-1, 1)*32000).astype(np.int16) for k, w in waves.items()}
        try:
            row = measures(list(signals.values()))
        except ValueError as exc:
            if str(exc) != "Insufficient harmonic speech":
                raise
            continue
        acoustics.append(row)
        matched(output/str(index), signals)
    print(len(controls), "units: pitch and step error (cents), energy error, pitch SD, measured and predicted energy SD")
    for key, value in zip(models, torch.stack(controls).nanmean(0), strict=True):
        print(key, value.cpu().numpy().round(4))
    print(len(acoustics), "resyntheses: Mel, HNR, HNR error, frame motion, spectral curvature")
    for key, value in zip(("measured", *models), np.mean(acoustics, 0), strict=True):
        print(key, value.round(4))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("checkpoints", nargs="+", type=Path)
    compare(**vars(cli.parse_args()))
