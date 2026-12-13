#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure slow and fast pitch transfer without changing the text or timing."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.response_data import sample, inner, STEP, RATE
from experiments.neural.response_mel import network, context, original
from experiments.neural.predicted_clock import voiced_targets


def components(t, freq, values):
    angle = 2*np.pi*freq*t
    x = np.column_stack([np.sin(angle), np.cos(angle), np.ones_like(t)])
    a, b, _ = np.linalg.lstsq(x, values, rcond=None)[0]
    return np.hypot(a, b), np.degrees(np.arctan2(b, a))


@torch.no_grad()
def run(root):
    models = []
    for weights in torch.load(root/"mel.pt", weights_only=True):
        m = network().cuda().eval()
        m.load_state_dict(weights)
        models.append(m)

    def estimate(data):
        x = context(torch.from_numpy(data["mel"]).cuda())
        return torch.stack([m(x) for m in models]).mean(0).squeeze(-1).cpu().numpy()*300

    responses = []
    ranges = []
    for key, (name, part, _, _) in sample(True).items():
        if not inner(name):
            continue
        with np.load(root/"probes"/(key+".npz")) as data:
            words = data["words"]
            voiced = data["speech"] & (data["voice"] > .5)
            ref, active, f0 = original(name, part)
            target = voiced_targets(words, voiced, ref, active*f0)
            hz = data["hz"][1]
            valid = (target > 0) & (hz > 0)
            x = np.stack([1200*np.log2(target[valid]/194), data["pitch"][1, valid],
                          estimate(data)[1, valid], 1200*np.log2(hz[valid]/194)])
            ranges.append(np.ptp(np.percentile(x, [10, 90], axis=1), axis=0))
        with np.load(root/"sine"/(key+".npz")) as data:
            if not np.array_equal(data["words"], words):
                raise ValueError("Word clock changed")
            t = np.arange(len(words))*STEP/RATE
            hz = data["hz"]
            valid = voiced & (hz > 0).all(0)
            measures = [data["pitch"], estimate(data), 1200*np.log2(hz.clip(min=1)/194)]
            responses.append([[components(t[valid], freq, (m[i+3, valid]-m[i, valid])/2)
                               for m in measures] for i, freq in enumerate((1, 4, 8))])
    print("passages", len(ranges), "median P90-P10", np.median(ranges, 0).round(2))
    for freq, row in zip((1, 4, 8), np.median(responses, 0)):
        print(freq, "Hz amplitude and phase", row.round(2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    run(cli.parse_args().root)
