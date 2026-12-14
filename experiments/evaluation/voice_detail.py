# SPDX-License-Identifier: GPL-3.0-only
"""Compare short-time dynamics and harmonicity on paired inventory reconstructions."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile
import torch

from experiments.neural.vocoder_resolution import hnr
from inference.models.vocoder import RATE, STEP, spectrum


def measures(waves):
    x = torch.tensor(np.stack(waves), dtype=torch.float32)/32000
    mel = spectrum(x).numpy()*20/np.log(10)
    frames = np.arange(mel.shape[1])*STEP/RATE
    h = np.stack([hnr(w, frames) for w in waves])
    use = (mel[0].max(-1) > -39) & (h[0] > 10) & np.isfinite(h).all(0)
    use[:4] = use[-4:] = False
    adjacent = use[1:] & use[:-1]
    if adjacent.sum() < 10:
        raise ValueError("Insufficient harmonic speech")
    diff = mel[:, use]-mel[0, use]
    balanced = diff-diff.mean((1, 2), keepdims=True)
    return np.stack([abs(balanced).mean((1, 2)), np.median(h[:, use], 1),
                     abs(h[:, use]-h[0, use]).mean(1),
                     abs(np.diff(mel, axis=1)[:, adjacent]).mean((1, 2)),
                     abs(np.diff(mel[:, use], n=2, axis=2)).mean((1, 2))], axis=1)


def inventory(folder):
    values = []
    for path in sorted(folder.glob("*-*-*")):
        signals = []
        for i in range(7):
            rate, wave = wavfile.read(path/f"{i}.wav")
            if rate != RATE:
                raise ValueError("Unexpected sample rate")
            signals.append(wave)
        values.append(measures(signals))
    print(len(values), "inventory passages")
    print("mel MAE, median HNR, HNR MAE, frame difference, spectral second difference")
    for label, row in zip(("original", "measured-anchor", "measured-hifi", "measured-big",
                           "predicted-anchor", "predicted-hifi", "predicted-big"),
                          np.mean(values, 0), strict=True):
        print(label, row.round(3))


@torch.inference_mode()
def corrected(root):
    from experiments.evaluation.voice_naturalness import short_panel
    from experiments.neural.vocoder_reconstruction import load
    from experiments.neural.vocos_harmonics import aligned_mel
    from experiments.evaluation.mel_texture import HEADS
    from inference.cli import WORK, load_network, vocoder
    from inference.readers import DEFAULT

    state = torch.load(WORK/"neural"/(DEFAULT+".pt"), weights_only=True, map_location="cpu")
    reader = load_network(state).cuda().eval()
    decoder = vocoder("cuda", state)
    models = {"anchor": decoder}
    for label, name in HEADS.items():
        cfg = torch.load(root/"fit"/(name+".pt"), weights_only=True, map_location="cpu")
        models[label] = decoder.corrected(cfg)
    values = []
    panel = short_panel()
    for (key, clip, parts), (k, wave, mel) in zip(panel, load(panel), strict=True):
        if key != k:
            raise ValueError("Inventory key mismatch")
        x = aligned_mel(reader, state["vocab"], clip, parts, mel)
        signals = [wave]+[m(x)[0] for m in models.values()]
        values.append(measures([np.rint(s.cpu().numpy().clip(-1, 1)*32000) for s in signals]))
    for label, row in zip(("original", *models), np.mean(values, 0), strict=True):
        print(label, row.round(3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    torch.set_num_threads(1)
    args = cli.parse_args()
    inventory(args.folder/"all")
    corrected(args.folder)
