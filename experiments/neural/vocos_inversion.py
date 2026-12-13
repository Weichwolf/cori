# SPDX-License-Identifier: GPL-3.0-only
"""Distill Mel inputs optimized through a frozen Vocos decoder on inventory audio."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from experiments.neural.retime_freeze import split
from experiments.neural.vocos_harmonics import (
    BANDS, aligned_mel, amplitude, average, harmonic_targets, harmonicity, inventory_passages,
)
from inference.cli import load_network, vocoder
from inference.models.vocoder import RATE, SIZE, slaney
from inference.models.vocos_decoder import INPUT_LIMIT, MelInputAdapter, move_centres


MODES = ("recorded", "inverted", "waveform")
SEEDS = (881, 882)
WIDTH = 96


class Analysis:
    def __init__(self, state):
        self.decoder = vocoder("cuda", state).network.requires_grad_(False)
        self.window = torch.hann_window(SIZE, device="cuda")
        self.bank = slaney().cuda()
        self.hz = torch.fft.rfftfreq(SIZE, 1/RATE, device="cuda")
        self.edges = np.searchsorted(self.hz.cpu().numpy(), BANDS).tolist()

    def measure(self, mel, target):
        logmel, logmag, mask, harmonic, weight, valid = target
        wave = self.decoder(mel.transpose(1, 2))
        mag = amplitude(wave, self.window)
        error = (mag @ self.bank).clamp_min(1e-5).log()-logmel
        level = (error.mean(-1)*valid).sum(-1)/valid.sum(-1).clamp_min(1)
        offset = level[:, None, None]
        shape = average((error-offset).abs().mean(-1), valid)
        edge = self.edges[-1]
        spectrum = average((mag[..., :edge].clamp_min(.015).log()-logmag[..., :edge]-offset)
                           .abs().mean(-1), valid)
        balance, _ = harmonicity(mag, mask, self.edges)
        periodic = average((balance-harmonic).abs(), weight*valid[..., None])
        return torch.stack((shape, spectrum, periodic, level.abs().mean()))

    @torch.no_grad()
    def data(self, state):
        reader = load_network(state).cuda()
        data = [[], []]
        for key, name, parts, wave, mel in inventory_passages():
            predicted = move_centres(aligned_mel(reader, state["vocab"], name, parts, mel))[0]
            mag = amplitude(wave[None], self.window)[0]
            recorded = (mag @ self.bank).clamp_min(1e-5).log()
            harmonic_mask, harmonic, weight = harmonic_targets(wave, len(mel), mag, self.hz, self.edges)
            if predicted.shape != recorded.shape:
                raise ValueError("Mismatched native frame clocks")
            data[split(name)].append((key, predicted.cpu(), recorded.cpu(),
                                      mag.clamp_min(.015).log().cpu(), harmonic_mask.half().cpu(),
                                      harmonic.cpu(), weight.cpu()))
        return data


def batch(rows):
    lengths = torch.tensor([len(r[1]) for r in rows], device="cuda")
    columns = tuple(zip(*(r[1:] for r in rows), strict=True))
    padding = (-11.51, -11.51, -4.2, 0., 0., 0., -11.51)
    fields = [pad_sequence(values, batch_first=True, padding_value=value).cuda().float()
              for values, value in zip(columns, padding[:len(columns)], strict=True)]
    predicted, recorded, logmag, harmonic_mask, harmonic, weight, *teacher = fields
    t = torch.arange(recorded.shape[1], device=lengths.device)
    guard = (t >= 6) & (t < lengths[:, None]-6)
    active = (recorded.amax(-1) > -7.5) & guard
    return predicted, (recorded, logmag, harmonic_mask, harmonic, weight, active), teacher


def objective(values):
    return values[0]+.25*values[1]+.12*values[2]+.12*values[3]


def invert(analysis, initial, target, steps):
    delta = torch.zeros_like(initial, requires_grad=True)
    opt = torch.optim.AdamW([delta], lr=.08, fused=True)
    scores = {}
    bounds = INPUT_LIMIT*((initial.amax(-1, keepdim=True)+8)*.5).clamp(0, 1)
    for step in range(steps+1):
        mel = initial+delta
        metrics = analysis.measure(mel, target)
        if step in (0, min(20, steps), steps):
            scores[step] = metrics.detach().cpu()
        if step == steps:
            break
        loss = objective(metrics)+.018*delta.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            delta.copy_(torch.maximum(torch.minimum(delta, bounds), -bounds))
    return mel.detach(), scores


def teacher_cache(analysis, data, steps):
    scores = [{}, {}]
    groups = [[], []]
    for fold, rows in enumerate(data):
        # Bucket similar lengths so artificial padding stays well away from scored frames.
        rows.sort(key=lambda r: len(r[1]))
        for start in range(0, len(rows), 6):
            subset = rows[start:start+6]
            predicted, target, _ = batch(subset)
            inferred, values = invert(analysis, predicted, target, steps)
            for i, row in enumerate(subset):
                groups[fold].append((*row, inferred[i, :len(row[1])].cpu()))
            conditions = [("aligned", values)]
            if fold:
                _, recorded = invert(analysis, target[0], target, steps)
                conditions.append(("recorded", recorded))
            for kind, curve in conditions:
                for step, metrics in curve.items():
                    scores[fold].setdefault(f"{kind}-{step}", []).append(metrics)
            if start % 48 == 0:
                print("inversion", fold, start+len(subset), "of", len(rows), flush=True)
    return groups, [{key: torch.stack(v).mean(0).tolist() for key, v in fold.items()} for fold in scores]


def fit(analysis, fitting, inner, mode, seed, steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MelInputAdapter(WIDTH).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0006, fused=True)
    best, weights, curve = float("inf"), None, {}
    for step in range(1, steps+1):
        model.train()
        ids = rng.integers(len(fitting), size=6)
        predicted, target, (inferred,) = batch([fitting[i] for i in ids])
        recorded, _, _, _, _, mask = target
        got = model(predicted)
        mel_target = inferred if mode == "inverted" else recorded
        loss = average(F.smooth_l1_loss(got, mel_target, reduction="none", beta=.15).mean(-1), mask)
        anchor = average((got-predicted).square().mean(-1), mask)
        if mode == "waveform":
            loss = .20*loss+objective(analysis.measure(got, target))
        loss = loss+.045*anchor
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step not in (min(75, steps), min(200, steps), steps):
            continue
        with torch.no_grad():
            model.eval()
            values = torch.stack([analysis.measure(model(x), y) for x, y, _ in inner]).mean(0)
        curve[step] = values.cpu().tolist()
        if objective(values).item() < best:
            best = objective(values).item()
            weights = step, {name: p.detach().cpu().clone() for name, p in model.state_dict().items()}
        print(mode, seed, step, "inner", [round(x, 5) for x in curve[step]], flush=True)
    return weights, curve


def run(args):
    args.output.mkdir(parents=True)
    with args.parent.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    state = torch.load(args.parent, weights_only=True, map_location="cpu")
    if state.get("vocoder") != "vocos" or "vocos_input_adapter" in state:
        raise ValueError("Expected a Vocos parent without a fitted input adapter")
    analysis = Analysis(state)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    original = analysis.data(state)
    print("inventory passages", [len(group) for group in original], flush=True)
    rows, teacher = teacher_cache(analysis, original, args.inversion_steps)
    del original
    elapsed = time.monotonic()-start
    result = {"parent": digest, "teacher": teacher, "inversion_steps": args.inversion_steps,
              "prepare_and_invert_seconds": elapsed, "fits": {}}
    print("teacher", json.dumps(teacher), "seconds", round(elapsed, 2), flush=True)
    inner = [batch(rows[1][j:j+6]) for j in range(0, len(rows[1]), 6)]
    for mode in MODES:
        for seed in SEEDS:
            start = time.monotonic()
            (step, weights), curve = fit(analysis, rows[0], inner, mode, seed, args.fit_steps)
            key = f"{mode}-{seed}"
            torch.save(dict(state, vocos_input_adapter={"width": WIDTH, "weights": weights}),
                       args.output/f"{key}.pt")
            result["fits"][key] = {"step": step, "curve": curve, "seconds": time.monotonic()-start}
    result["peak_mib"] = torch.cuda.max_memory_allocated()//2**20
    (args.output/"results.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--inversion-steps", type=int, default=60)
    cli.add_argument("--fit-steps", type=int, default=400)
    args = cli.parse_args()
    if min(args.inversion_steps, args.fit_steps) < 1:
        cli.error("Step counts must be positive")
    torch.set_num_threads(1)
    run(args)
