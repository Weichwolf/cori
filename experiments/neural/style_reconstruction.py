#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Decode training-only autoencoder reconstructions against cached phone clocks."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.style_targets import WORK, records, original, generated, difference, regions, VALID
from experiments.neural.transition_playback import load_network, vocoder, blend, texture, write_pcm, RATE
from inference.models.reading_relative import envelope
from inference.models.reading_style import adjust
from inference.models.control_frames import expand


def rebuild(frames, silence, spans, codes):
    # Preserve the frozen prominence correction at the same phase of each phone.
    starts = np.flatnonzero(frames[:, -1] < -1+2/(7*np.exp(frames[:, -2])))
    old = np.diff(np.r_[starts, len(frames)])
    phones = frames[starts, :-3]
    counts, pitch, tilt = adjust(phones, old, silence, spans, codes)
    x = expand(phones, counts)
    offsets = np.repeat(starts, counts)+np.repeat(old, counts)*(x[:, -1]+1)/2-.5
    parent = np.interp(offsets, np.arange(len(frames)), frames[:, -3])
    return np.column_stack([x[:, :-2], tilt, pitch+parent, x[:, -2:]]).astype(np.float32)


@torch.inference_mode()
def run(args):
    training = records(WORK/"dash-joins", False)
    state = torch.load(args.model/"attention.pt", weights_only=True, map_location="cpu")
    net = load_network(state).cuda()
    decoder = vocoder("cuda", state)
    vocab = state["vocab"]
    saved = torch.load(args.model/"reconstruction.pt", weights_only=True)
    codes = {(key, index): y.numpy() for key, index, y in saved}
    if not all(key in training for key, _ in codes):
        raise ValueError("Reconstruction restricted to training passages")
    args.output.mkdir()
    keys = sorted(training, key=lambda k: hashlib.sha256(k.encode()).digest())[:64]
    residuals = []
    for key in keys:
        record = training[key]
        if int(record[0].split("-")[0]) in VALID:
            raise ValueError("Training only")
        text = record[2]
        spans = regions(text)[0]
        values = np.array([codes.get((key, i), np.zeros(5)) for i in range(len(spans))])
        frames = np.load(args.folder/(key+".npy"))
        decoded = rebuild(frames, vocab["#"], spans, values)
        np.save(args.output/(key+".npy"), decoded)
        x = torch.from_numpy(decoded)[None].cuda()
        mel = net(x, torch.ones(x.shape[:2], device=x.device, dtype=torch.bool))[0]
        wave = blend(decoder(mel), texture(net, text, x, mel))[0]
        gain = envelope(text, x, state["relative"])
        if gain is not None:
            wave = wave*gain
        write_pcm(wave.cpu().numpy(), args.output/(key+".wav"), RATE)
        real = original(record, True)
        audio = [generated(folder, key, vocab) for folder in (args.folder, args.output)]
        for i, (a, b, _) in enumerate(spans):
            if (key, i) not in codes:
                continue
            diff = [difference(real, pred, a, b) for pred in audio]
            if all(d is not None for d in diff):
                residuals.append(diff)
    print("training regions", len(residuals), np.abs(residuals).mean(0).round(4))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    torch.set_num_threads(1)
    run(cli.parse_args())
