#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Calibrate the level of projected speech against surrounding narration."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.style_data import dialogue_records, WORK
from experiments.neural.relative_levels import energies, levels, word_clock, STEP, wavfile
from inference.models.reading_relative import envelope
from inference.models.reading_narration import calls, call_model


def examples(folder, silence):
    work = WORK/"dash-joins"
    rows, samples = [], []
    for key, record in dialogue_records(work, False).items():
        for a, b, cues in calls(record[2]):
            p, r = energies(work, record, folder, key, silence)
            delta = r-p
            target = delta[a:b].mean()-delta[~record[3].astype(bool)].mean()
            fold = int(hashlib.sha256(record[0].encode()).hexdigest(), 16)%5
            samples.append((key, record, a, b, r))
            rows.append([*cues, target, fold])
    return samples, torch.tensor(rows, device="cuda", dtype=torch.float32)


def fit(data, width, seed, fold):
    torch.manual_seed(seed)
    model = call_model(width).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.02)
    train = data[:, -1] != fold
    x, y = data[:, :8], data[:, 8]
    for _ in range(60):
        loss = F.smooth_l1_loss(model(x[train]).flatten(), y[train], beta=2.)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model(x[~train]).flatten().detach().clamp(0, 5), model.cpu().state_dict()


def waveform(folder, samples, data, silence):
    errors = []
    for (key, record, a, b, real), fold in zip(samples, data[:, -1], strict=True):
        median = data[data[:, -1] != fold, 8].median().clamp(0, 5).item()
        cfg = dict(calls=dict(median=median, silence=silence))
        frames = np.load(folder/(key+".npy"))
        _, wave = wavfile.read(folder/(key+".wav"))
        gain = envelope(record[2], torch.from_numpy(frames)[None], cfg).numpy()
        signal = np.clip(wave[:len(gain)]*gain, -32768, 32767)
        delta = real-levels(signal, word_clock(frames), frames[:, 2] != silence, STEP, len(real))
        errors.append(abs(delta[a:b].mean()-delta[~record[3].astype(bool)].mean()))
    print("smoothed median MAE", np.mean(errors), "improved", sum(np.array(errors)<data[:, 8].abs().cpu().numpy()))


def run(folder, dest):
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    silence = state["vocab"]["#"]
    samples, data = examples(folder, silence)
    seeds = range(551, 555)
    results = []
    for width in (0, 2, 8):
        errors = []
        pooled = []
        for fold in range(5):
            valid = data[:, -1] == fold
            if width:
                pred = torch.stack([fit(data, width, s, fold)[0] for s in seeds]).mean(0)
            else:
                pred = data[~valid, 8].median().clamp(0, 5)
            pooled.extend((pred-data[valid, 8]).abs().tolist())
            errors.append((pred-data[valid, 8]).abs().mean().item())
        print(len(data), width, np.mean(pooled), np.round(errors, 2), flush=True)
        results.append((np.mean(pooled), width))
    print("unchanged", data[:, 8].abs().mean().item(), "median", data[:, 8].median().item())
    _, width = min(results)
    if width:
        states = [fit(data, width, s, -1)[1] for s in seeds]
    else:
        states = []
    config = dict(width=width, states=states, silence=silence)
    if not width:
        config["median"] = data[:, 8].median().clamp(0, 5).item()
        waveform(folder, samples, data, silence)
    dest.mkdir()
    torch.save(dict(state, relative=dict(state["relative"], calls=config)), dest/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.folder, args.output)
