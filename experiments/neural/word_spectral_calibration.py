# SPDX-License-Identifier: GPL-3.0-only
"""Fit smooth output-spectrum corrections on inventory words with a fixed text clock."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.neural.retime_freeze import panel, split
from experiments.neural.spectral_clock import digest
from experiments.neural.vocos_harmonics import BANDS, amplitude, average, harmonicity
from inference.cli import load_network, vocoder
from inference.models.vocoder import RATE, SIZE, STEP, slaney
from inference.models.vocos_decoder import move_centres

ARMS = ("word-global", "frame-adaptive", "word-adaptive")
SEEDS = (911, 912)
KNOTS = 16


@dataclass
class Passage:
    hidden: torch.Tensor
    magnitude: torch.Tensor
    phase: torch.Tensor
    keep: torch.Tensor
    pooling: torch.Tensor
    frame_target: torch.Tensor
    word_target: torch.Tensor
    harmonic_mask: torch.Tensor
    voiced: torch.Tensor
    harmonic_anchor: torch.Tensor
    level_anchor: torch.Tensor


def centre(spectrum):
    return spectrum-spectrum.mean(-1, keepdim=True)


class Analysis:
    def __init__(self, state):
        self.net = vocoder("cuda", state).network.requires_grad_(False)
        self.window = self.net.window
        self.bank = slaney().cuda()
        self.hz = torch.fft.rfftfreq(SIZE, 1/RATE, device="cuda")
        self.edges = np.searchsorted(self.hz.cpu().numpy(), BANDS).tolist()
        # Triangular gains on a mel-spaced grid, with a fixed transition above 8 kHz.
        at = self.hz.clamp(max=8000).div(700).log1p()/np.log1p(8000/700)*(KNOTS-1)
        taper = ((10000-self.hz)/2000).clamp(0, 1)
        self.basis = (1-(at[:, None]-torch.arange(KNOTS, device="cuda")).abs()).clamp_min(0)
        self.basis *= taper[:, None]

    def render(self, mag, phase):
        from minimal_vocoders.vocos import istft_same

        return istft_same(torch.polar(mag.exp().clamp(max=100), phase), SIZE, STEP, self.window)

    def analyse(self, wave, harmonic_mask):
        magnitude = amplitude(wave, self.window)
        spectrum = (magnitude @ self.bank).clamp_min(1e-5).log()
        balance, _ = harmonicity(magnitude, harmonic_mask, self.edges)
        return spectrum[0], balance[0]

    @torch.no_grad()
    def passage(self, reader, row):
        _, _, _, _, specs, keep, words, _, speech, controls, _, _ = row
        specs, keep, words, speech, controls = (v.cuda() for v in (specs, keep, words, speech, controls))
        # Retain only fully matched words away from the immediate analysis edges.
        valid_word = torch.unique(words[keep])
        mapping = (valid_word[:, None] == words) & speech
        count = mapping.sum(-1)
        selected = ((mapping & keep).sum(-1) == count) & (count >= 3)
        selected &= ~(mapping[:, :4].any(-1) | mapping[:, -4:].any(-1))
        mapping = mapping[selected]
        if not len(mapping):
            raise ValueError("Inventory passage has no eligible words")
        pooling = mapping.float()/count[selected, None]
        keep = mapping.any(0)
        mel, _, pitch, voicing, _ = reader(controls[None], torch.ones_like(keep[None]))
        hidden = self.net.backbone(move_centres(mel).transpose(1, 2))
        magnitude, phase = self.net.out(hidden).transpose(1, 2).chunk(2, dim=1)
        f0 = (194*(pitch[..., None]/5).exp()).clamp(85, 470)
        nearest = (self.hz/f0).round().clamp_min(1)
        mask = (-.5*((self.hz-nearest*f0)/(.19*f0).clamp(18, 32)).square()).exp()
        base, harmonic = self.analyse(self.render(magnitude, phase), mask)
        target = specs.float()
        return Passage(hidden[0], magnitude, phase, keep, pooling, centre(target[:, 0]),
                       pooling @ centre(target[:, 1]), mask, keep & (voicing[0] > 1),
                       harmonic, base.mean(-1))

    def losses(self, model, passage):
        gain = model(passage.hidden) @ self.basis.T
        wave = self.render(passage.magnitude+gain.T[None], passage.phase)
        spectrum, harmonic = self.analyse(wave, passage.harmonic_mask)
        shaped = centre(spectrum)
        word = F.smooth_l1_loss(passage.pooling @ shaped, passage.word_target, beta=.35)
        frame = average(F.smooth_l1_loss(shaped, passage.frame_target, reduction="none",
                                         beta=.35).mean(-1), passage.keep)
        harmonic_drift = average((harmonic-passage.harmonic_anchor).abs().mean(-1), passage.voiced)
        level = average((spectrum.mean(-1)-passage.level_anchor).abs(), passage.keep)
        correction = gain.square().mean()
        return torch.stack((word, frame, harmonic_drift, level, correction))

    def checkpoint(self, state, model):
        weights = {key: value.cpu().clone() for key, value in self.net.out.state_dict().items()}
        count = self.basis.size(0)
        if model.weight is not None:
            weights["weight"][:count] += (self.basis @ model.weight).cpu()
        weights["bias"][:count] += (self.basis @ model.bias).cpu()
        return dict(state, vocos_projection=weights)


class Correction(torch.nn.Module):
    def __init__(self, width, adaptive):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(KNOTS, device="cuda"))
        self.weight = torch.nn.Parameter(torch.zeros(KNOTS, width, device="cuda")) if adaptive else None

    def forward(self, hidden):
        if self.weight is None:
            return self.bias.expand(hidden.size(0), -1)
        return F.linear(hidden, self.weight, self.bias)


@torch.no_grad()
def prepare(cache, parent, state, analysis):
    data = torch.load(cache, weights_only=True, map_location="cpu")
    if not data["decoder_input"] or data["parent"] != digest(parent):
        raise ValueError("Expected the frozen text-clock cache for this reader")
    expected = {key: split(name) for key, name, *_ in panel()}
    reader = load_network(state).cuda().eval()
    fold = [[], []]
    for row in data["clocks"][0]:
        key, group = row[:2]
        if expected.pop(key, None) != group:
            raise ValueError(f"Unexpected inventory passage {key}")
        fold[group].append(analysis.passage(reader, row))
    print("Passages", [len(rows) for rows in fold], "words",
          [sum(len(p.pooling) for p in rows) for rows in fold], flush=True)
    return fold


def objective(values, word):
    primary, secondary = (values[0], values[1]) if word else (values[1], values[0])
    return primary+.15*secondary+.32*values[2]+.22*values[3]+.15*values[4]


@torch.no_grad()
def measure(analysis, model, passages):
    return torch.stack([analysis.losses(model, passage) for passage in passages]).mean(0)


def fit(analysis, state, fitting, inner, arm, seed, steps, output):
    start = time.monotonic()
    rng = np.random.default_rng(seed)
    word = arm != "frame-adaptive"
    model = Correction(analysis.net.out.in_features, arm != "word-global")
    groups = [{"params": [model.bias], "lr": .015}]
    if model.weight is not None:
        groups.append({"params": [model.weight], "lr": .00018})
    opt = torch.optim.AdamW(groups, fused=True)
    curve = {0: measure(analysis, model, inner).tolist()}
    best, selected = float("inf"), None
    for step in range(1, steps+1):
        draws = rng.integers(len(fitting), size=4)
        values = torch.stack([analysis.losses(model, fitting[i]) for i in draws]).mean(0)
        loss = objective(values, word)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step not in (min(50, steps), min(175, steps), steps):
            continue
        measured = measure(analysis, model, inner)
        curve[step] = measured.tolist()
        selection = objective(measured, word=True).item()
        if not np.isfinite(selection):
            raise ValueError("Nonfinite internal score")
        if selection < best:
            best, selected = selection, step
            with torch.no_grad():
                torch.save(analysis.checkpoint(state, model), output)
        print(arm, seed, step, [round(x, 5) for x in curve[step]], flush=True)
    return dict(step=selected, curve=curve, seconds=time.monotonic()-start,
                parameters=sum(p.numel() for p in model.parameters()))


def run(args):
    state = torch.load(args.parent, map_location="cpu", weights_only=True)
    if state.get("vocoder") != "vocos" or "vocos_input_adapter" in state:
        raise ValueError("Expected a Vocos parent without a Mel adapter")
    args.output.mkdir(parents=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    analysis = Analysis(state)
    fitting, inner = prepare(args.cache, args.parent, state, analysis)
    results = dict(parent=digest(args.parent), preparation_seconds=time.monotonic()-start, fits={})
    for arm in args.arms:
        for seed in args.seeds:
            name = f"{arm}-{seed}"
            results["fits"][name] = fit(analysis, state, fitting, inner, arm, seed, args.steps,
                                        args.output/f"{name}.pt")
            results["peak_mib"] = torch.cuda.max_memory_allocated()//2**20
            (args.output/"results.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    cli.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    cli.add_argument("--steps", type=int, default=400)
    args = cli.parse_args()
    if args.steps < 1 or len(set(args.arms)) != len(args.arms) or len(set(args.seeds)) != len(args.seeds):
        cli.error("Use a positive step count and unique arms and seeds")
    torch.set_num_threads(1)
    run(args)
