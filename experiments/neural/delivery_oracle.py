#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure actual training PCM after applying bounded observed residuals."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.delivery_data import WORK, STEP, RATE, records, regions, word_clock, reference, synthesis, residual
from experiments.neural.style_reconstruction import rebuild, load_network, vocoder, blend, texture, write_pcm
from inference.models.reading_relative import envelope, smooth_gain
from inference.models.reading_delivery import gains


@torch.inference_mode()
def run(folder):
    data = records(WORK/"dash-joins", False)
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    state["style"] = {}
    net = load_network(state).cuda()
    decoder = vocoder("cuda", state)
    vocab = state["vocab"]
    table = torch.load(folder/"delivery.pt", weights_only=True)
    codes = {(k, i): y[0].nan_to_num().clamp(-1, 1).numpy() for k, i, held, _, y in table if not held}
    keys = sorted({k for k, _ in codes}, key=lambda k: hashlib.sha256(k.encode()).digest())[:64]
    out = folder/"oracle"
    out.mkdir()
    errors = []
    for k in keys:
        record = data[k]
        real = reference(record, True)
        text = record[2]
        rows, _ = regions(text)
        values = np.stack([codes[k, i] for i in range(len(rows))])
        frames = np.load(folder/"inverted"/(k+".npy"))
        f = rebuild(frames, vocab["#"], rows, values[:, :5])
        np.save(out/(k+".npy"), f)
        x = torch.from_numpy(f)[None].cuda()
        mel = net(x, torch.ones(x.shape[:2], device=x.device, dtype=torch.bool))[0]
        wave = blend(decoder(mel), texture(net, text, x, mel))[0]
        gain = envelope(text, x, state["relative"])
        if gain is not None:
            wave *= gain
        db = gains(rows, values, word_clock(f), f[:, 2] != vocab["#"])
        wave *= smooth_gain(np.repeat(db, STEP), x.device)
        write_pcm(wave.cpu().numpy(), out/(k+".wav"), RATE)
        readings = [synthesis(p, k, vocab, len(record[3])) for p in (folder/"inverted", out)]
        real[0][:, 3:] = np.minimum.reduce([r[0][:, 3:] for r in [real, *readings]])
        for a, b, _ in rows:
            errors.append([residual(real, r, a, b) for r in readings])
    y = np.abs(errors)
    y = np.where(np.isfinite(y).all(1, keepdims=True), y, np.nan)
    print("support", np.isfinite(y[:, 0]).sum(0), "MAE", np.nanmean(y, 0).round(4))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    torch.set_num_threads(1)
    run(cli.parse_args().folder)
