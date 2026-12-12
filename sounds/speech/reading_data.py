# SPDX-License-Identifier: GPL-3.0-only
"""Prepare full reading units for neural acoustic models at the vocoder frame rate."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import torch

from bank import RATE as ORIGINAL
from build_bank import load_pcm
from control_data import check
from vocoder import RATE, STEP, spectrum


def prepare(root, units, output):
    spans = json.loads(units.read_bytes())
    cache = {}
    output.mkdir()
    total = 0
    for row in json.loads((root/"clips.json").read_bytes()):
        check(row)
        name = row["id"]
        if name not in spans:
            continue
        a = round(row["offset_seconds"]*ORIGINAL)
        raw = load_pcm(root/"decoded", row["track"], cache)
        x = raw[a:a+round(row["duration"]*ORIGINAL)].astype(np.float32)/32768
        x = resample_poly(x, 1, 2)
        mel = spectrum(torch.from_numpy(x).cuda()).cpu().numpy()
        np.save(output/(name+".npy"), mel.astype(np.float16))
        total += len(mel)
    print(len(spans), "clips", total, "frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "units", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.root, args.units, args.output)
