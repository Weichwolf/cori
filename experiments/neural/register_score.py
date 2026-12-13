#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Score inner training calls after text-only playback and export matched excerpts."""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.register_render import WORK, subset, alternatives, layout
from experiments.neural.delivery_data import reference, synthesis, residual, word_clock, STEP, RATE
from experiments.evaluation.listening_pairs import normalize


def compare(root, fold=2, boosted=False):
    models = ("inverted", "direct", "groups")
    if boosted:
        models = ("inverted", "direct", "boost")
    data = subset(fold)
    for key in data:
        for m in models:
            if not all((root/m/(key+ext)).is_file() for ext in (".wav", ".npy")):
                raise ValueError("Incomplete frozen panel")
    vocab = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")["vocab"]
    errors = []
    for key, rec in data.items():
        name, group, text, q = rec
        real = reference(rec, True)
        readings = [synthesis(root/m, key, vocab, len(q)) for m in models]
        real[0][:, 3:] = np.minimum.reduce([r[0][:, 3:] for r in [real, *readings]])
        a, b = group[0][0], group[-1][1]
        i, j = group[0][2], group[-1][3]
        with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as d:
            words = d["onset"][i:j].cumsum()[d["idx"][a:b]-i]-1
            wave = resample_poly(d["x"][160*a:160*b], 441, 320)
        wavfile.write(root/(key+".wav"), RATE, np.rint(wave.clip(-1, 1)*32767).astype(np.int16))
        units = layout(text)
        for n, _, _ in alternatives(units):
            l, r, _, tokens, *_ = units[n]
            error = np.stack([residual(real, p, l, r) for p in readings])[:, [0, 1, 3, 4]]
            print(key, n, " ".join(tokens), error.round(2))
            errors.append(error)
            clips = []
            for m in ("", *models):
                ids = word_clock(np.load(root/m/(key+".npy"))) if m else words
                start = round(np.searchsorted(ids, l)*(STEP if m else RATE*.01))
                x = normalize(root/m/(key+".wav"))
                clips.extend([x[max(0, start-1500):start+3*RATE], np.zeros(5500)])
            out = np.concatenate(clips)
            wavfile.write(root/f"{key}-{n}-panel.wav", RATE, (30000*out/abs(out).max()).astype(np.int16))
    y = np.abs(errors)
    np.save(root/"errors.npy", np.stack(errors))
    print("MAE", np.nanmean(np.where(np.isfinite(y).all(1, keepdims=True), y, np.nan), 0))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    torch.set_num_threads(1)
    compare(cli.parse_args().root)
