# SPDX-License-Identifier: GPL-3.0-only
"""Fit a stochastic excitation head on frozen predicted Vocos features."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from experiments.neural.retime_freeze import split
from experiments.neural.vocos_harmonics import (BANDS, aligned_mel, amplitude, average,
                                                harmonic_targets, harmonicity, inventory_passages)
from inference.cli import WORK, load_network, vocoder
from inference.models.reading_excitation import Excitation, coefficients, synthesize
from inference.models.vocoder import RATE, SIZE, STEP, slaney
from experiments.neural.vocoder_resolution import hnr
from inference.models.vocos_decoder import move_centres
from inference.readers import DEFAULT


def noise_target(reference, predicted):
    """Estimate missing diffuse amplitude from excess periodicity on fitting speech."""
    supported = (reference >= 6) & (predicted >= 10) & np.isfinite(reference+predicted)
    result = np.zeros_like(reference)
    missing = 10**(-reference[supported]/10)-10**(-predicted[supported]/10)
    result[supported] = np.sqrt(np.clip(1.5*missing, 0, .16))
    return result


@torch.no_grad()
def prepare(parent, context, supervised):
    window, bank, edges = context
    reader = load_network(parent).cuda().eval()
    decoder = vocoder("cuda", parent).network
    hz = torch.fft.rfftfreq(SIZE, 1/RATE, device="cuda")
    groups = [[], []]
    for key, name, parts, wave, mel in inventory_passages():
        predicted = aligned_mel(reader, parent["vocab"], name, parts, mel)
        hidden = decoder.backbone(move_centres(predicted).transpose(1, 2))
        spec = coefficients(decoder, hidden)
        target = amplitude(wave[None], window)[0]
        mask, harmonic, weight = harmonic_targets(wave, len(mel), target, hz, edges)
        logmel = (target @ bank).clamp_min(1e-5).log()
        extra = ()
        if supervised:
            times = (np.arange(len(mel))+.5)*STEP/RATE
            source = hnr(wave.cpu().numpy(), times)
            output = hnr(synthesize(spec, window)[0].cpu().numpy(), times)
            extra = (torch.as_tensor(noise_target(source, output), device="cuda", dtype=torch.float32),)
        groups[split(name)].append((hidden[0], spec[0], logmel, mask.half(), harmonic, weight, *extra))
    return groups


def batch(rows):
    x = [pad_sequence(v, batch_first=True) for v in zip(*rows, strict=True)]
    lengths = torch.tensor([len(row[0]) for row in rows], device=x[0].device)
    t = torch.arange(x[0].shape[1], device=lengths.device)[None]
    active = (t >= 4) & (t < lengths[:, None]-4) & (x[2].amax(-1) > -4.5)
    return *x, active


def losses(model, data, context, noise):
    window, bank, edges = context
    hidden, spec, logmel, mask, harmonic, weight, *extra, valid = data
    adjusted = model(hidden, spec, noise) if model else spec
    mag = amplitude(synthesize(adjusted, window), window)
    mel = (mag @ bank).clamp_min(1e-5).log()
    delta = mel-logmel
    level = (delta.mean(-1)*valid).sum(1)/valid.sum(1).clamp_min(1)
    shape = average((delta-level[:, None, None]).abs().mean(-1), valid)
    balance, _ = harmonicity(mag, mask, edges)
    periodic = average((balance-harmonic).abs(), weight*valid[..., None])
    # Compare the amount of motion per band over the entire speech unit.
    pairs = valid[:, 1:] & valid[:, :-1]

    def motion(x):
        return (x.diff(dim=1).abs()*pairs[..., None]).sum(1)/pairs.sum(1, keepdim=True).clamp_min(1)

    terms = [shape, periodic, (motion(mel)-motion(logmel)).abs().mean(), level.abs().mean()]
    if extra:
        estimate = model.ratio(hidden) if model else torch.zeros_like(hidden[..., :32])
        terms.append(average((estimate-extra[0][..., None]).square().mean(-1), valid))
    return torch.stack(terms)


@torch.no_grad()
def validate(model, checks, context):
    return torch.stack([losses(model, data, context, noise) for data, noise in checks]).mean(0)


def run(folder, supervised):
    folder.mkdir(parents=True)
    torch.set_num_threads(1)
    parent = torch.load(WORK/"neural"/(DEFAULT+".pt"), map_location="cpu", weights_only=True)
    edges = np.searchsorted(np.fft.rfftfreq(SIZE, 1/RATE), BANDS).tolist()
    context = torch.hann_window(SIZE, device="cuda"), slaney().cuda(), edges
    train, dev = prepare(parent, context, supervised)
    gen = torch.Generator(device="cuda").manual_seed(1600)
    checks = []
    for i in range(0, len(dev), 4):
        data = batch(dev[i:i+4])
        checks.append((data, torch.randn(data[1].shape, dtype=torch.complex64, device="cuda", generator=gen)))
    print(len(train), len(dev), "parent", validate(None, checks, context).tolist(), flush=True)
    weights = torch.tensor([1., .65, .35, .2]+([10.] if supervised else []), device="cuda")
    modes = [("noise", 48), ("joint", 48), ("joint", 128)]
    if not supervised:
        modes.insert(0, ("gain", 48))
    for mode, width in modes:
        for seed in (1601, 1602):
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = Excitation(width, mode).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=.001)
            curve = []
            best = float("inf")
            start = time.monotonic()
            for step in range(1, 601):
                data = batch([train[i] for i in rng.choice(len(train), 4, replace=False)])
                cost = losses(model, data, context, torch.randn_like(data[1])) @ weights
                opt.zero_grad()
                cost.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                if step in (25, 75, 150, 300, 600):
                    scores = validate(model, checks, context)
                    value = float(scores @ weights)
                    curve.append(round(value, 5))
                    if value < best:
                        best, choice, metrics = value, step, scores.tolist()
                        state = {k: v.cpu() for k, v in model.state_dict().items()}
            print(mode, width, seed, curve, choice, np.round(metrics, 5), round(time.monotonic()-start, 2),
                  flush=True)
            torch.save(dict(width=width, mode=mode, weights=state), folder/f"{mode}-{width}-{seed}.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--supervised", action="store_true")
    run(**vars(cli.parse_args()))
