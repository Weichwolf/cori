#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit Vocos's waveform projection to Cori with and without harmonic supervision."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.inflection_ceiling import track
from experiments.neural.retime_freeze import panel, split, WORK
from experiments.neural.vocoder_reconstruction import load
from experiments.neural.vocoder_resolution import hnr
from inference.models.vocoder import RATE, SIZE, STEP, slaney
from inference.models.vocos_decoder import VocosDecoder, move_centres

BANDS = (125, 750, 1600, 3500, 7500)
SEEDS = (853, 854)


def amplitude(audio, window):
    pad = (SIZE-STEP)//2
    frames = F.pad(audio, (pad, pad), mode="reflect").unfold(-1, SIZE, STEP)
    return torch.fft.rfft(frames*window).abs()


def harmonicity(magnitude, mask, edges):
    power = magnitude.square()
    harmonic = power*mask
    partition = torch.stack([torch.stack((harmonic[..., a:b].sum(-1), power[..., a:b].sum(-1)), -1)
                             for a, b in zip(edges[:-1], edges[1:], strict=True)], -2)
    periodic, total = partition.unbind(-1)
    ratio = (periodic+1e-5).log()-(total-periodic+1e-5).clamp_min(1e-5).log()
    return ratio, total


def average(x, mask):
    return (x*mask).sum()/mask.sum().clamp_min(1)


@torch.no_grad()
def prepare(model, window, bank, hz, edges):
    base = []
    groups = [[], []]
    for key, name, part, _, _ in panel():
        frames = (part[-1][1]-part[0][0])*RATE/(100*STEP)
        if 90 <= frames <= 650:
            base.append((key, name, part))
    for (key, name, _), (loaded, wave, m) in zip(base, load(base), strict=True):
        if loaded != key:
            raise ValueError("Mismatched inventory order")
        targets = amplitude(wave[None], window)[0]
        logmel = (targets @ bank).clamp_min(1e-5).log()
        x = move_centres(m[None])
        # Include a mildly smoothed input to account for oversmoothing by the text model.
        smooth = F.avg_pool1d(x.transpose(1, 2), 3, stride=1, padding=1, count_include_pad=False)
        hidden = torch.cat([model.backbone(x.transpose(1, 2)), model.backbone(smooth)])
        timepoints = (np.arange(len(m))+.5)*STEP/RATE
        y = wave.cpu().numpy()
        f0 = track(y, RATE, timepoints, 485)
        reliable = (f0 > 0) & (hnr(y, timepoints) >= 10.)
        pitch = torch.as_tensor(f0, device=wave.device, dtype=torch.float32).clamp_min(85.)
        harmonic_bin = (hz/pitch[:, None]).round().clamp_min(1.)
        distance = (hz-harmonic_bin*pitch[:, None]).abs()
        width = (.19*pitch[:, None]).clamp(18., 32.)
        mask = (-(distance/width).square()*.5).exp()
        harmonic, power = harmonicity(targets, mask, edges)
        # Weight only voiced bands with usable power, relative to the same frame.
        weight = power/(.02*power.sum(-1, keepdim=True)+1e-5)
        weight = weight.clamp(max=1)*torch.as_tensor(reliable[:, None], device=wave.device)
        groups[split(name)].append((hidden.half(), logmel, targets.clamp_min(.015).log(), mask.half(),
                                    harmonic, weight))
    return groups


def batch(rows, variant):
    hidden, logmel, target, mask, harmonic, weight = zip(*rows, strict=True)
    length = torch.tensor([len(x) for x in logmel], device=logmel[0].device)
    out = tuple(pad_sequence(x, batch_first=True) for x in (
        [v[variant] for v in hidden], logmel, target, mask, harmonic, weight))
    timepoints = torch.arange(out[0].shape[1], device=length.device)
    return *out, (timepoints >= 4) & (timepoints < length[:, None]-4)


def errors(head, pack, context):
    from minimal_vocoders.vocos import istft_same

    window, bank, edges = context
    h, logmel, target, mask, harmonic, weight, valid = pack
    mag, phase = head(h.float()).transpose(1, 2).chunk(2, dim=1)
    audio = istft_same(torch.polar(mag.clamp(max=np.log(100.)).exp(), phase), SIZE, STEP, window)
    mag = amplitude(audio, window)
    delta = (mag @ bank).clamp_min(1e-5).log()-logmel
    active = valid & (logmel.amax(-1) > -4.5)
    level = (delta.mean(-1)*active).sum(-1)/active.sum(-1).clamp_min(1)
    mel = average((delta-level[:, None, None]).abs().mean(-1), active)
    logmag = mag[..., :edges[-1]].clamp_min(.015).log()
    spectrum = average((logmag-target[..., :edges[-1]]-level[:, None, None]).abs().mean(-1), active)
    balance, _ = harmonicity(mag, mask, edges)
    periodic = average((balance-harmonic).abs(), weight*active[..., None])
    return torch.stack((mel, spectrum, periodic, level.abs().mean()))


def run(args):
    decoder = VocosDecoder("cuda").network.requires_grad_(False)
    window = torch.hann_window(SIZE, device="cuda")
    bank = slaney().cuda()
    hz = torch.fft.rfftfreq(SIZE, 1/RATE, device="cuda")
    edges = np.searchsorted(hz.cpu().numpy(), BANDS).tolist()
    context = (window, bank, edges)
    train, inner = prepare(decoder, window, bank, hz, edges)
    report = {"passages": [len(train), len(inner)],
              "seconds": [sum(len(row[1]) for row in s)*STEP/RATE for s in (train, inner)], "curves": {}}
    print({k: v for k, v in report.items() if k != "curves"}, flush=True)
    dev = [batch(inner[j:j+4], 0) for j in range(0, len(inner), 4)]
    tune = decoder.out
    original = {k: v.detach().clone() for k, v in tune.state_dict().items()}
    with torch.no_grad():
        report["base"] = torch.stack([errors(tune, p, context) for p in dev]).mean(0).tolist()
    print("base", report["base"], "trainable", sum(p.numel() for p in tune.parameters()), flush=True)
    parent = torch.load(args.parent, map_location="cpu", weights_only=True)
    if parent.get("generator") or parent.get("vocos_projection"):
        raise ValueError("Expected an unadapted waveform decoder in the parent checkpoint")
    args.output.mkdir()
    tune.requires_grad_(True)
    for mode, weight in (("spectral", 0.), ("harmonic", .35)):
        for seed in args.seeds:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            tune.load_state_dict(original)
            opt = torch.optim.AdamW(tune.parameters(), lr=.00005, fused=True, weight_decay=0.)
            name = f"{mode}-{seed}"
            curve = report["curves"][name] = {}
            selected = None
            best = float("inf")
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            for step in range(1, args.steps+1):
                rows = [train[j] for j in rng.integers(len(train), size=3)]
                mel, spectrum, periodic, level = errors(tune, batch(rows, int(step%3 == 0)), context)
                loss = mel+.35*spectrum+weight*periodic+.15*level
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(tune.parameters(), 1.)
                opt.step()
                if step in (25, 100, 200, args.steps):
                    with torch.no_grad():
                        val = torch.stack([errors(tune, p, context) for p in dev]).mean(0)
                    metric = float(val @ val.new_tensor([1., .35, .20, .15]))
                    if not np.isfinite(metric):
                        raise ValueError("Nonfinite selection score")
                    curve[step] = val.tolist()
                    print(name, step, curve[step], flush=True)
                    if metric < best:
                        best = metric
                        selected = {k: v.detach().cpu().clone() for k, v in tune.state_dict().items()}
                        curve["selected"] = step
            curve["seconds"] = time.monotonic()-start
            curve["peak_mib"] = torch.cuda.max_memory_allocated()/2**20
            dest = args.output/name
            dest.mkdir()
            torch.save(dict(parent, vocoder="vocos", vocos_projection=selected), dest/"attention.pt")
    (args.output/"training.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parent", type=Path, default=WORK/"inverted/attention.pt")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Steps must be positive")
    torch.set_num_threads(1)
    run(args)
