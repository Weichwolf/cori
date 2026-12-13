#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure what is retained at the same time points through mel resynthesis."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import parselmouth
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.vocoder_reconstruction import WORK, RATE, STEP, inventory, load
from experiments.neural.inflection_ceiling import track
from experiments.neural.voice_colour import setup, analyse
from inference.models.reading_colour import Colour


VOWEL_STARTS = set("aeiouɛɜɑɪʊəʌɔɒæʉɐɨ")
FRICATIVES = {"s", "z", "f", "v", "ʃ", "ʒ", "θ", "ð", "h"}
STOPS = {"p", "t", "k", "b", "d", "ɡ"}


def kind(phone):
    if phone[0] in VOWEL_STARTS:
        return "vowel"
    if phone in FRICATIVES:
        return "fricative"
    if phone in STOPS:
        return "stop"
    return "other"


def hnr(wave, times):
    sound = parselmouth.Sound(wave.astype(float), RATE).to_harmonicity_cc(time_step=.01, minimum_pitch=85)
    i = np.rint((times-sound.x1)/sound.dx).astype(int)
    v = sound.values[0, i.clip(0, sound.n_frames-1)]
    return np.where((i >= 0) & (i < sound.n_frames) & (v > -100), v, np.nan)


@torch.inference_mode()
def run(root):
    decoder, window, bands = setup()
    detail = torch.load(WORK/"voice-tail/detail344/attention.pt", weights_only=True,
                        map_location="cpu")["generator"]
    cfg = torch.load(root/"spectrum/attention.pt", weights_only=True, map_location="cpu")
    head = Colour(cfg["colour_width"]).cuda().eval()
    head.load_state_dict(cfg["colour"])
    models = (("frozen", decoder, None), ("detail", decoder.adapted(detail), None),
              ("compensated", decoder, head))
    held = inventory()[1]
    labels = {k: (name, p[0][0]) for k, name, p in held}
    frame_groups, pitch_values = defaultdict(list), defaultdict(list)
    for key, wave, x in load(held):
        name, start = labels[key]
        times = np.arange(len(x))*STEP/RATE
        with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as d:
            frames = (start+np.floor(times*100+1e-6).astype(int)).clip(max=len(d["idx"])-1)
            phone = d["labels"][d["idx"][frames]]
        label = np.array([kind(p) for p in phone])
        samples = wave.cpu().numpy()
        reference_hz = track(samples, RATE, times, 620)
        reference_hnr = hnr(samples, times)
        active = (phone != "#") & (x.amax(-1).cpu().numpy() > -4.5)
        active[:3] = active[-3:] = False
        for name, dec, net in models:
            m = x[None] if net is None else net(x[None])
            out = dec(m)
            z = analyse(out, window, bands)[0]
            delta = (z-x).cpu().numpy()
            delta -= delta[active].mean()
            for g in ("vowel", "fricative", "stop", "other"):
                frame_groups[name, g].extend(abs(delta[active & (label == g)]).mean(1)*8.68589)
            output = out[0].cpu().numpy()
            f0 = track(output, RATE, times, 620)
            strength = hnr(output, times)
            voiced = active & (label == "vowel") & (reference_hz > 0)
            cents = 1200*abs(np.log2(f0[voiced].clip(min=1)/reference_hz[voiced]))
            strong = voiced & (reference_hnr >= 10) & np.isfinite(strength)
            pitch_values[name].append((len(cents), (cents < 100).sum(), strong.sum(),
                                       np.nansum(abs(strength[strong]-reference_hnr[strong]))))
    for k, values in frame_groups.items():
        print(*k, len(values), round(float(np.mean(values)), 3))
    for k, values in pitch_values.items():
        v = np.sum(values, axis=0)
        print(k, "strong points and pitch hit", v[:3].astype(int).tolist(),
              "mean HNR error", round(v[3]/v[2], 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.root)
