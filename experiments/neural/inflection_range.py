#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Probe acoustic pitch transfer on new text and isolated training mel reconstruction."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.inflection_ceiling import track, STEP, RATE, WORK
from experiments.neural.transition_playback import load_network, vocoder, frame_inputs, read_lexicon
from experiments.neural.register_data import scripts, VALID
from inference.models.vocoder import spectrum

NOTES = [160, 200, 240, 280, 320, 360, 400, 440, 480, 520]


@torch.inference_mode()
def sweep(state, decoder, root):
    net = load_network(state).cuda()
    lexicon = read_lexicon(WORK/"hard20/pronunciation.dict")
    print("pitch_bins", net.pitch_bins)
    cases = json.loads(Path("experiments/protocols/modern-inflection.json").read_bytes())["cases"]
    outputs = []
    for key, text in cases:
        x = frame_inputs(net, text, lexicon, state).cuda()
        valid = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
        pitch, voice = net(x, valid, pitch_only=True)
        f = x.repeat(len(NOTES), 1, 1)
        f[:, :, -3] += 5*torch.log(torch.tensor(NOTES, device=x.device)[:, None]/194)-pitch
        mel, _, command, *_ = net(f, valid.expand(len(f), -1))
        waves = decoder(mel).cpu().numpy()
        times = (np.arange(x.size(1))+.5)*STEP/RATE
        mask = (voice[0].cpu().numpy() > 2) & (x[0, :, 2].cpu().numpy() != state["vocab"]["#"])
        values = []
        for note, z, wave in zip(NOTES, command.cpu().numpy(), waves):
            hz = track(wave, RATE, times, 620)[mask]
            values.append(np.stack([194*np.exp(z[mask]/5), hz], 1))
            if key == "b":
                wavfile.write(root/f"{note}.wav", RATE, wave)
        outputs.append(np.stack(values))
    for note, z in zip(NOTES, np.concatenate(outputs, 1)):
        hz = z[z[:, 1] > 0, 1]
        print(note, len(z), len(hz), "median command", round(np.median(z[:, 0]), 1),
              "decoded", np.percentile(hz, [10, 50, 90]).round(1),
              "within 100 cents", round((abs(1200*np.log2(hz/note)) <= 100).sum()/len(z), 3))


@torch.inference_mode()
def reconstruction(decoder):
    work = WORK/"dash-joins"
    values = []
    for name, chapter, g, text in scripts(work):
        if chapter in VALID:
            raise ValueError("Training only")
        if "!" not in text or "“" not in text:
            continue
        a, b = g[0][0], g[-1][1]
        with np.load(work/"control-all"/(name+".npz")) as d:
            wave = d["x"][160*a:160*b]
        times = (np.arange(b-a)+.5)*.01
        hz = track(wave, 16000, times, 620)
        high = hz > 420
        if high.sum() < 6:
            continue
        audio = torch.tensor(resample_poly(wave, 441, 320), device="cuda")[None]
        reconstructed = decoder(spectrum(audio))[0].cpu().numpy()
        pred = track(reconstructed, RATE, times, 620)
        values.append(np.stack([hz[high], pred[high]], 1))
    x = np.concatenate(values)
    common = x[x[:, 1] > 0]
    print("training reconstructions", len(values), len(x), len(common), "high", (x[:, 1] > 420).sum(),
          "within 100 cents", (abs(1200*np.log2(common[:, 1]/common[:, 0])) <= 100).sum())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--hold", action="store_true")
    args = cli.parse_args()
    root = args.root
    root.mkdir()
    torch.set_num_threads(1)
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    decoder = vocoder("cuda", state)
    state["hold_top_bin"] = args.hold
    sweep(state, decoder, root)
    if not args.hold:
        reconstruction(decoder)
