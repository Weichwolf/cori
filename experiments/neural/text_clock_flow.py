# SPDX-License-Identifier: GPL-3.0-only
"""Compare direct Mel residuals and conditional flow on the reader's phone clock."""

import argparse
import json
from pathlib import Path
import time
from typing import NamedTuple

import numpy as np
import torch

from experiments.neural.acoustic_capacity import FrozenAcoustics
from experiments.neural.flow_trials import scores
from experiments.neural.mel_scales_waveform import Waveform
from experiments.neural.spectral_clock import average, digest
from experiments.neural.vocos_pitch_matched import pack
from experiments.neural.willows_trials import features
from inference.cli import WORK, load_network
from inference.models.reading_flow import Flow
from training.corpus.splits import VALID

SEEDS = (1001, 1002)
WIDTH = 160
INTEGRATION = 6
TEMPERATURE = .35


class Frames(NamedTuple):
    hidden: torch.Tensor
    mel: torch.Tensor
    pitch: torch.Tensor
    voice: torch.Tensor
    active: torch.Tensor
    support: torch.Tensor
    raw: torch.Tensor
    target: torch.Tensor

    @property
    def prosody(self):
        return torch.stack((self.pitch, self.voice.sigmoid()), -1)


@torch.no_grad()
def aligned_rows(encoder, data, rng, silence):
    clock, mel, fitting, _ = data
    ids = fitting.sample(3072, rng)
    valid = ids >= 0
    raw = mel[ids].float()
    x = clock[ids, :-1].float()*valid[..., None]
    base, _, pitch, voice, _ = encoder.reader(x, valid)
    active = valid & (x[..., 2] != silence)
    return Frames(encoder.hidden, base, pitch, voice, active, active, raw, raw)


@torch.no_grad()
def text_rows(encoder, rows, silence):
    x, _, raw, matched, keep, _, _, valid, _ = pack(rows)
    base, _, pitch, voice, _ = encoder.reader(x, valid)
    active = valid & (x[..., 2] != silence)
    return Frames(encoder.hidden, base, pitch, voice, active, active & keep, raw, matched)


def waveform_cost(renderer, pack, mel, reference=None):
    decoded, harmony = renderer.measure(mel, pack.pitch)
    if reference is None:
        with torch.no_grad():
            _, reference = renderer.measure(pack.mel, pack.pitch)
    mask = pack.support.clone()
    mask[:, :28] = mask[:, -28:] = False
    error = average((decoded-pack.raw).abs().mean(-1), mask)
    drift = average((harmony-reference).abs().mean(-1), mask & (pack.voice > 1.))
    return error, drift


@torch.no_grad()
def assess(model, renderer, inner, temperature=0., integration=INTEGRATION):
    result = []
    for values, reference in inner:
        output = values.mel if model is None else model.sample(
            values.mel, values.active, temperature, integration,
            prosody=values.prosody, hidden=values.hidden,
        )
        magnitude, motion = scores(output, values.raw, values.support).mean(0)
        wave, drift = waveform_cost(renderer, values, output, reference)
        result.append(torch.stack((magnitude, motion, wave, drift)))
    return torch.stack(result).mean(0)


def training_loss(model, values, rng):
    mel = values.mel
    target = ((values.target-mel).clamp(-3, 3))*values.support[..., None]
    if model.direct:
        start = torch.zeros_like(target)
        t = mel.new_zeros((len(mel), 1, 1))
    else:
        start = torch.randn(target.shape, device=mel.device, generator=rng)
        t = torch.rand((len(mel), 1, 1), device=mel.device, generator=rng)
    direction = target-start
    current = start+t*direction
    with torch.autocast("cuda", dtype=torch.bfloat16):
        condition = model.conditioning(values.prosody, values.hidden)
        prediction = model(mel, values.active, current, t, condition)
    fit_weight = values.support.float()+.10*(values.active & ~values.support)
    focus = ((torch.arange(80, device=mel.device)-20)/20).clamp(.10, 1.)
    velocity = average(((prediction-direction).square()*focus).mean(-1), fit_weight)
    endpoint = current+(1-t)*prediction
    output = model.apply_residual(mel, endpoint, values.active)
    return velocity, output


def fit(args, state, encoders, renderer, aligned, train, inner, direct, seed, silence):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    noise = torch.Generator(device="cuda").manual_seed(seed+2000)
    model = Flow(WIDTH, pitched=True, protect=True, channels=state["width"], direct=direct).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00045, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=.00008)
    name = "direct" if direct else "flow"
    curve, best = {}, float("inf")
    starts = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, args.steps+1):
        if step % 2:
            values = aligned_rows(encoders[0], aligned, rng, silence)
        else:
            size = 1 if step % 8 == 0 else 5
            values = text_rows(encoders[1], [train[i] for i in rng.integers(len(train), size=size)], silence)
        residual, output = training_loss(model, values, noise)
        if step % 8 == 0:
            wave, drift = waveform_cost(renderer, values, output)
            residual = residual+.25*wave+.15*drift
        opt.zero_grad(set_to_none=True)
        residual.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        schedule.step()
        if step not in {min(250, args.steps), min(850, args.steps), args.steps}:
            continue
        centre = assess(model.eval(), renderer, inner)
        curve[step] = dict(centre=centre.tolist())
        if not direct:
            curve[step]["sample"] = assess(model, renderer, inner, TEMPERATURE).tolist()
        value = float(centre @ centre.new_tensor([1., .10, .35, .15]))
        print(name, seed, step, round(value, 6), curve[step], flush=True)
        if not np.isfinite(value):
            raise ValueError("Nonfinite text-clock selection loss")
        if value < best:
            best, selected = value, step
            weights = {key: value.cpu() for key, value in model.state_dict().items()}
            saved = dict(state, flow=weights, flow_width=WIDTH, flow_pitch="predicted", flow_context=True,
                         flow_protect=True, flow_direct=direct, flow_integration=INTEGRATION)
            modes = ((name, 0.),) if direct else ((name, 0.), ("sample", TEMPERATURE))
            for label, scale in modes:
                checkpoint = args.output/f"{label}-{seed}.pt"
                temporary = checkpoint.with_suffix(".tmp")
                torch.save(dict(saved, flow_scale=scale), temporary)
                temporary.replace(checkpoint)
        model.train()
    return dict(curve=curve, selected=selected, seconds=time.monotonic()-starts,
                parameters=sum(p.numel() for p in model.parameters()),
                peak_mib=torch.cuda.max_memory_allocated()//2**20)


def screen(args, renderer, inner, fingerprint):
    original = json.loads((args.output/"results.json").read_text())
    if original["parent"] != fingerprint:
        raise ValueError("Sampling screen needs the same fitted acoustic parent")
    report = {}
    for seed in SEEDS:
        path = args.output/f"flow-{seed}.pt"
        saved = torch.load(path, weights_only=True, map_location="cpu")
        model = load_network(saved).flow.cuda().eval()
        measures = {}
        for steps in (6, 12, 24):
            for temperature in (0., .35, .7, 1.):
                values = assess(model, renderer, inner, temperature, steps).tolist()
                measures[f"{steps}/{temperature:g}"] = values
                print(seed, steps, temperature, [round(v, 5) for v in values], flush=True)
        report[seed] = measures
    (args.output/"sampling-screen.json").write_text(json.dumps(report, indent=2)+"\n")


def run(args):
    state = torch.load(args.parent, weights_only=True, map_location="cpu")
    cache = torch.load(args.clock, weights_only=True, map_location="cpu", mmap=True)
    fingerprint = digest(args.parent)
    if state.get("vocoder") != "vocos" or "flow" in state or cache["parent"] != fingerprint:
        raise ValueError("Expected the exact unmodified Vocos parent of the frozen text clock")
    train, held = cache["groups"]
    train_tracks, held_tracks = [{int(row[0].split("-")[0]) for row in group} for group in (train, held)]
    if train_tracks & (held_tracks | VALID):
        raise ValueError("Text-clock fitting and validation chapters overlap")
    text_encoder = FrozenAcoustics(state)
    renderer = Waveform(state)
    silence = state["vocab"]["#"]
    inner = []
    with torch.no_grad():
        for row in held[::4]:
            values = text_rows(text_encoder, [row], silence)
            _, harmony = renderer.measure(values.mel, values.pitch)
            inner.append((values, harmony))
    if args.sampling_screen:
        return screen(args, renderer, inner, fingerprint)
    root = WORK/"dash-joins"
    units = json.loads((root/"clause-units.json").read_text())
    tracks = {int(name.split("-")[0]) for name in units}
    chosen = {track for track in tracks if track % 5 != 2 and track not in (held_tracks | VALID)}
    aligned = features(root, state, VALID | held_tracks, selected_tracks=chosen | held_tracks)
    encoders = FrozenAcoustics(state, aligned=True), text_encoder
    result = dict(parent=fingerprint, fitting=len(train), inner=len(inner),
                  baseline=assess(None, renderer, inner).tolist(), runs={})
    print("Baseline", result["baseline"], flush=True)
    args.output.mkdir(parents=True)
    for seed in SEEDS:
        for direct in (True, False):
            label = f"{'direct' if direct else 'flow'}-{seed}"
            result["runs"][label] = fit(args, state, encoders, renderer, aligned, train, inner, direct, seed, silence)
            (args.output/"results.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "clock", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--steps", type=int, default=2400)
    cli.add_argument("--sampling-screen", action="store_true", help="Measure integration and noise on the internal split")
    args = cli.parse_args()
    if args.sampling_screen and not (args.output/"results.json").is_file():
        cli.error("A sampling screen requires the existing fit results")
    if not args.sampling_screen and (args.steps < 1 or args.output.exists()):
        cli.error("A positive step count and unused output path are required")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    run(args)
