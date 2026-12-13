#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Test pitch movement on novel text, separate from training-only reconstruction."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.upper_probe import WORK, track, RATE, STEP, frame_inputs, read_lexicon, load_network, vocoder, Upper
from experiments.neural.upper_trials import partition

MODELS = ("hold", "bands-771", "large-771")


def prepare(root, state):
    state["hold_top_bin"] = True
    heads = {}
    for m in MODELS:
        if m == "hold":
            heads[m] = None
            continue
        cfg = torch.load(root/(m+".pt"), weights_only=True)
        head = Upper(**cfg["args"])
        head.load_state_dict(cfg["weights"])
        heads[m] = head.cuda().eval()
    return heads


def summary(values):
    for name, blocks in values.items():
        x = np.concatenate(blocks)
        for high in (False, True):
            v = x[(x[:, 0] > 420) == high]
            if len(v):
                delta = abs(1200*np.log2(v[:, 1].clip(min=1)/v[:, 0]))
                print(name, "high" if high else "lower", len(v), "voiced", (v[:, 1] > 0).sum(),
                      "hit", (delta <= 100).sum(), "median cents", round(np.median(delta), 1))


@torch.inference_mode()
def movement(root, state, decoder, heads):
    net = load_network(state).cuda()
    lexicon = read_lexicon(WORK/"hard20/pronunciation.dict")
    cases = json.loads(Path("experiments/protocols/modern-inflection.json").read_bytes())["cases"]
    values = {m: [] for m in heads}
    for key, text in cases:
        x = frame_inputs(net, text, lexicon, state).cuda()
        valid = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
        pitch, voice = net(x, valid, pitch_only=True)
        phase = torch.linspace(0., 1., x.size(1), device=x.device)
        target = 260+260*torch.sin(2*torch.pi*phase).square()
        x[0, :, -3] += 5*torch.log(target/194)-pitch[0]
        mel, _, tone, logits, _ = net(x, valid)
        times = (np.arange(x.size(1))+.5)*STEP/RATE
        mask = (voice[0].cpu().numpy() > 2) & (x[0, :, 2].cpu().numpy() != state["vocab"]["#"])
        for name, head in heads.items():
            z = mel if head is None else head(mel, tone, logits)
            audio = decoder(z)[0].cpu().numpy()
            hz = track(audio, RATE, times, 620)
            values[name].append(np.stack([target.cpu().numpy(), hz], 1)[mask])
            if key in ("b", "g"):
                wavfile.write(root/f"motion-{key}-{name}.wav", RATE, audio)
    print("two rises per sentence")
    summary(values)


@torch.inference_mode()
def reconstruct(root, decoder, heads):
    # Only training inventory records. Observed clocks never enter text-only playback.
    values = {m: [] for m in heads}
    for name, a, text, _, mel, _, tone, voice, mask in partition(root)[1]:
        times = np.arange(len(mel))*STEP/RATE
        target = 194*(tone/5).exp().numpy()
        outputs = [h(mel[None].cuda(), tone[None].cuda(), voice[None].cuda())[0]
                   if h else mel.cuda() for h in heads.values()]
        for key, audio in zip(heads, decoder(torch.stack(outputs)).cpu().numpy(), strict=True):
            hz = track(audio, RATE, times, 620)
            values[key].append(np.stack([target, hz], 1)[mask.numpy()])
            if name in ("309-0019", "329-0028", "329-0034"):
                wavfile.write(root/f"{name}-{a}-{key}.wav", RATE, audio)
    print("training reconstruction on inner chapters")
    summary(values)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    root = cli.parse_args().root
    torch.set_num_threads(1)
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    decoder = vocoder("cuda", state)
    heads = prepare(root, state)
    movement(root, state, decoder, heads)
    reconstruct(root, decoder, heads)
