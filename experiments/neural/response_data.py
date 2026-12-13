#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Probe the neural audio path on fixed inventory phone clocks."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import parselmouth
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.cadence_data import sample, WORK
from experiments.neural.transition_playback import frame_inputs, load_network, read_lexicon, vocoder, texture, blend, word_clock, RATE, STEP, VALID
from inference.models.reading_relative import envelope

CENTS = 240/np.log(2)


def inner(name):
    return hashlib.sha256(name.encode()).digest()[0] < 51


def measure(signal, length):
    sound = parselmouth.Sound(signal.astype(float), RATE)
    pitch = sound.to_pitch(.01, 85, 420)
    ids = np.rint(((np.arange(length)+.5)*STEP/RATE-pitch.x1)/pitch.dx).astype(int)
    return pitch.selected_array["frequency"][ids.clip(0, pitch.n_frames-1)]


@torch.inference_mode()
def freeze(root, modulation=False):
    records = sample(True)
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    net = load_network(state).cuda()
    decoder = vocoder("cuda", state)
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    root.mkdir(exist_ok=True)
    for n, (key, (name, _, text, q)) in enumerate(records.items()):
        if int(name.split("-")[0]) in VALID:
            raise ValueError("Training only")
        if modulation and not inner(name):
            continue
        path = root/(key+".npz")
        if path.exists():
            continue
        frames = frame_inputs(net, text, lex, state)
        words = word_clock(frames[0].numpy())
        if len(q) != words[-1]+1:
            raise ValueError("Clock mismatch")
        gain = envelope(text, frames, state["relative"])
        shifts = [-100, 0, 100, 50] if inner(name) else [-100, 0, 100]
        if modulation:
            t = np.arange(len(words))*STEP/RATE
            sine = 100*np.sin(2*np.pi*np.array([1., 4., 8.])[:, None]*t)
            shifts = np.concatenate([-sine, sine])
        else:
            shifts = np.array(shifts)[:, None]
        x = frames.cuda().repeat(len(shifts), 1, 1)
        x[:, :, -3] += x.new_tensor(shifts)/CENTS
        mel, _, pitch, voice, _ = net(x, torch.ones(x.shape[:2], device="cuda", dtype=torch.bool))
        raw = decoder(mel)
        hz = []
        for i in range(len(shifts)):
            audio = blend(raw[i:i+1], texture(net, text, frames, mel[i:i+1])).cpu()
            if gain is not None:
                audio *= gain
            hz.append(measure(audio[0].numpy(), len(words)))
        active = frames[0, :, 2].numpy() != state["vocab"]["#"]
        temp = path.with_suffix(".tmp.npz")
        np.savez(temp, words=words, speech=active, mel=mel.cpu().numpy().astype(np.float16),
                 voice=voice[1].sigmoid().cpu().numpy(), pitch=pitch.cpu().numpy()*CENTS,
                 hz=np.array(hz, dtype=np.float32))
        temp.replace(path)
        if n%32 == 0:
            print(n, key, flush=True)
    print("complete", len(list(root.glob("*.npz"))), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    torch.set_num_threads(1)
    cli.add_argument("--modulation", action="store_true")
    args = cli.parse_args()
    freeze(args.output, args.modulation)
