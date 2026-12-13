#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Decode pitch sweeps with the same frozen top-band controls for every head."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.upper_trials import WORK, SEEDS, Upper
from experiments.neural.inflection_range import track, RATE, STEP, frame_inputs, read_lexicon, load_network, vocoder

NOTES = [320, 380, 400, 420, 440, 460, 480, 500, 520, 560]


def heads(root, models):
    result = {"hold": None}
    for m in models:
        for seed in SEEDS:
            cfg = torch.load(root/f"{m}-{seed}.pt", weights_only=True)
            model = Upper(**cfg["args"])
            model.load_state_dict(cfg["weights"])
            result[f"{m}-{seed}"] = model.cuda().eval()
    return result


@torch.inference_mode()
def run(root, models):
    state = torch.load(WORK/"inverted/attention.pt", map_location="cpu", weights_only=True)
    state["hold_top_bin"] = True
    net, decoder = load_network(state).cuda(), vocoder("cuda", state)
    lexicon = read_lexicon(WORK/"hard20/pronunciation.dict")
    cases = json.loads(Path("experiments/protocols/modern-inflection.json").read_bytes())["cases"]
    variants = heads(root, models)
    outputs = {k: [] for k in variants}
    for key, text in cases:
        x = frame_inputs(net, text, lexicon, state).cuda()
        valid = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
        pitch, voice = net(x, valid, pitch_only=True)
        f = x.repeat(len(NOTES), 1, 1)
        f[:, :, -3] += 5*torch.log(torch.tensor(NOTES, device=x.device)[:, None]/194)-pitch
        mel, _, tone, logits, _ = net(f, valid.expand(len(f), -1))
        times = (np.arange(x.size(1))+.5)*STEP/RATE
        mask = (voice[0].cpu().numpy() > 2) & (x[0, :, 2].cpu().numpy() != state["vocab"]["#"])
        for label, head in variants.items():
            z = mel if head is None else head(mel, tone, logits)
            if not torch.equal(z[:2], mel[:2]):
                raise ValueError("Ordinary tones changed")
            waves = decoder(z).cpu().numpy()
            outputs[label].append(np.stack([track(w, RATE, times, 620)[mask] for w in waves]))
            if key == "b" and (head is None or label.endswith("771")):
                for note, wave in zip(NOTES, waves):
                    wavfile.write(root/f"{label}-{note}.wav", RATE, wave)
    print("notes", NOTES, flush=True)
    for label, values in outputs.items():
        hz = np.concatenate(values, 1)
        error = abs(1200*np.log2(hz.clip(min=1)/np.array(NOTES)[:, None]))
        print(label, "hit", (error <= 100).mean(1).round(3), "median",
              np.nanmedian(np.where(hz > 0, hz, np.nan), 1).round())
        np.save(root/f"{label}.npy", hz)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("models", nargs="+")
    args = cli.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.models)
