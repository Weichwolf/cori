#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Inventory-only pitch-wheel search between two readings of 'matrimony'."""

import json

import numpy as np
import torch
from scipy.io import wavfile

from training.fit.check_accelerator import ROOT, interpolate
from experiments.archive.bank import CHANNEL, RATE, write_sample
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.intonation import increment, mix_bent, phase_table
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, to_midi

GUIDE = ROOT / "local/cori-speech/additional/guide-to-men/alignment"
OUTPUT = ROOT / "local/wheel-probe"


def take(clip, start, end):
    rows = json.loads((GUIDE / "clips.json").read_bytes())
    row = next(r for r in rows if r["id"] == clip)
    track = row["track"]
    if (row["role"] != "inventory" or track in EXCLUDED or not clip.startswith(f"{track}-")
            or "matrimony" not in row["text"]
            or not round(row["offset_seconds"] * RATE) <= start < end <= round(
                (row["offset_seconds"] + row["duration"]) * RATE)):
        raise ValueError(f"Not the expected inventory passage: {clip}")
    rate, pcm = wavfile.read(GUIDE / "decoded" / f"{track}.wav", mmap=True)
    if rate != RATE or len(pcm) < end:
        raise ValueError("Invalid decoded source")
    data = pcm[start:end].astype(float)
    fade = np.sin(np.linspace(0, np.pi / 2, 220)) ** 2
    data[:220] *= fade
    data[-220:] *= fade[::-1]
    return np.rint(data).astype(np.int16)


def cuda(values):
    return torch.tensor(values, device="cuda")


def make_loss(target):
    window = torch.hann_window(1100, device="cuda")
    hz = torch.linspace(0, RATE / 2, 1025, device="cuda")
    mel = 2595 * torch.log10(1 + hz / 700)
    edges = torch.linspace(0, 2595 * np.log10(1 + 8500 / 700), 50, device="cuda")
    filters = (1 - ((mel[None, :] - edges[1:-1, None]) / (edges[1] - edges[0])).abs()).clamp(min=0)

    def features(values):
        x = values.float()
        x = x / torch.sqrt(x.square().mean(dim=-1, keepdim=True) + 1e-8)
        spec = torch.stft(x, 2048, 220, 1100, window, return_complex=True)
        return 10 * torch.log10((filters @ spec.abs().square()).clamp(min=0.1))

    goal = features(cuda(target)[None])
    return lambda values: (features(values) - goal).abs().mean(dim=(1, 2))


def search(render, loss, count, limit):
    rng = np.random.default_rng(42)
    mean = np.zeros(count)
    std = np.full(count, 1700.)
    best = np.zeros(count, dtype=int)
    for _ in range(14):
        wheels = np.rint(rng.normal(mean, std, (64, count))).clip(-4096, 4096).astype(int)
        wheels[:, 0] = 0
        if limit:
            for j in range(1, count):
                prior = wheels[:, j - 1]
                wheels[:, j] = np.clip(wheels[:, j], prior - limit, prior + limit)
        wheels[0] = best
        wheels[1] = 0
        distance = loss(render(cuda(wheels))).cpu().numpy()
        score = distance + .00012 * np.abs(np.diff(wheels, axis=1)).mean(axis=1)
        elite = wheels[score.argsort()[:8]]
        best = elite[0]
        mean = elite.mean(0)
        std = np.maximum(elite.std(0), 50)
    return best


def audition(values):
    x = values.astype(float)
    return np.rint(2100 * x / np.sqrt(np.mean(x**2))).clip(-32768, 32767).astype("<i2")


def main():
    # Manually checked inventory word intervals in 44.1 kHz chapter frames.
    source = take("102-0003", 2300697, 2327157)
    target = take("107-0034", 17194370, 17221270)
    frames = len(target)
    table = cuda(phase_table())
    steps = cuda([increment(i * 4 / 8192) for i in range(-8192, 8192)])
    samples = cuda(np.pad(source.astype(np.int64), (3, 4)))
    anchors = np.array([0, *range(128, len(source), 2205)])
    section = torch.bucketize(torch.arange(frames, device="cuda"), cuda(anchors[1:]), right=True)

    def render(wheels):
        rates = steps[wheels[:, section] + 8192]
        return interpolate(samples, table, rates.cumsum(1) - rates)

    loss = make_loss(target)
    OUTPUT.mkdir(exist_ok=True)
    bank = {"bend_range": 4, "units": [
        {"key": 60, "velocity": 97, "file": "source.wav", "frames": len(source)}]}
    write_sample(OUTPUT / "source.wav", source.tobytes(), 60)
    (OUTPUT / 'bank.json').write_text(json.dumps(bank))
    views = [audition(target)]
    for name, limit in [("flat", None), ("free", 0), ("limited", 512)]:
        wheel = (np.zeros(len(anchors), dtype=int) if limit is None
                 else search(render, loss, len(anchors), limit))
        messages = [(0, (0x90 | CHANNEL, 60, 97))]
        for time, bend in zip(anchors[1:], wheel[1:] + 8192, strict=True):
            messages.append((int(time), (0xE0 | CHANNEL, int(bend & 127), int(bend >> 7))))
        messages.append((frames, (0x80 | CHANNEL, 60, 0)))
        path = OUTPUT / f"{name}.mid"
        to_midi({"frames": frames, "messages": messages}, path)
        replay = performance(path, bank, PRELUDE)
        pcm = mix_bent(replay, lambda _: source)[:frames]
        np.testing.assert_array_equal(pcm, render(cuda(wheel[None]))[0].cpu().numpy())
        maximum = np.abs(np.diff(wheel)).max() * 400 / 8192
        print(f"{name}: {loss(cuda(pcm)[None]).item():.4f} dB, max step {maximum:.2f} cents")
        views.append(audition(pcm))
    joined = np.concatenate([np.pad(v, (2205, 11025)) for v in views])
    write_sample(OUTPUT / "compare.wav", joined.tobytes())


if __name__ == "__main__":
    main()
