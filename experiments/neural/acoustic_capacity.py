# SPDX-License-Identifier: GPL-3.0-only
"""Compare decoder capacity under the same chapter split and text clock."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.neural.mel_scales_waveform import Waveform
from experiments.neural.spectral_clock import average, digest
from experiments.neural.vocos_pitch_matched import pack
from experiments.neural.willows_trials import features, reference_mix
from inference.cli import WORK, load_network
from inference.models.reading_spectral_context import SpectralContext
from training.corpus.splits import VALID

WIDTHS = (192, 384)
SEEDS = (971, 972)
FRAMES = 3584


class FrozenAcoustics:
    def __init__(self, state, *, aligned=False):
        self.reader = load_network(state).cuda().requires_grad_(False)
        if aligned and hasattr(self.reader, "prominence"):
            del self.reader.prominence
        self.hidden = None
        self.reader.back[-1].register_forward_hook(self.capture)

    def capture(self, _layer, _inputs, output):
        self.hidden = output

    @torch.no_grad()
    def __call__(self, controls, valid, teacher=None):
        mel, _, _, voice, _ = self.reader(controls, valid, teacher, force_teacher=teacher is not None)
        return self.hidden, mel, voice


def spectra(mel, original, base, speech, mix):
    error = mel-torch.lerp(base, original, mix)
    native = average(error.abs().mean(-1), speech)
    together = speech[:, 1:] & speech[:, :-1]
    transition = average(error.diff(dim=1).abs().mean(-1), together)
    hold = average((mel-base).square().mean(-1), speech)
    return native, transition, hold


def aligned_cost(encoder, model, inventory, ids, silence, mix, use_teacher=False):
    x, target, _, _ = inventory
    valid = ids >= 0
    source = x[ids].float().masked_fill(~valid[..., None], 0)
    original = target[ids].float()
    controls = source[..., :-1]
    teacher = None
    if use_teacher:
        hz = source[..., -1]
        voiced = hz > 0
        tone = (hz.clamp_min(1)/194).log()*5*voiced
        energy = (original.logsumexp(-1)-1)/2
        teacher = torch.stack((tone, voiced, energy), dim=-1)
    hidden, base, voice = encoder(controls, valid, teacher)
    phones = controls[..., 2]
    prediction = base if model is None else model(hidden, base, valid, phones, voice)
    return torch.stack(spectra(prediction, original, base, valid & (phones != silence), mix))


def free_cost(encoder, model, renderer, data, mix):
    x, _, original, _, speech, pitch, voice, valid, length = data
    hidden, base, logits = encoder(x, valid)
    mel = base if model is None else model(hidden, base, valid, x[..., 2], logits)
    costs = spectra(mel, original, base, speech, mix)
    # Decode a complete passage rather than a padded batch for the waveform loss.
    n = int(length[0])
    tone = pitch[:1, :n]
    decoded, harmonics = renderer.measure(mel[:1, :n], tone)
    with torch.no_grad():
        _, parent_harmonics = renderer.measure(base[:1, :n], tone)
    active = speech[:1, :n].clone()
    active[:, :28] = active[:, -28:] = False
    wave_cost = average((decoded-original[:1, :n]).abs().mean(-1), active)
    voiced = active & (voice[:1, :n] > 1.)
    harmonic = average((harmonics-parent_harmonics).abs().mean(-1), voiced)
    return torch.stack((*costs, wave_cost, harmonic))


@torch.no_grad()
def measure(model, encoders, renderer, aligned, free, mix, silence):
    train_encoder, text_encoder = encoders
    inventory, held = aligned
    aligned_score = torch.stack([aligned_cost(train_encoder, model, inventory, ids, silence, mix)
                                 for ids in held]).mean(0)
    text_score = torch.stack([free_cost(text_encoder, model, renderer, data, mix)
                              for data in free]).mean(0)
    return torch.cat((aligned_score, text_score))


def fit(args, state, encoders, renderer, aligned, extras, free, width, seed):
    torch.manual_seed(seed)
    silence = state["vocab"]["#"]
    model = SpectralContext(state["width"], width, silence).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00025, fused=True)
    rng = np.random.default_rng(seed)
    text_rng = np.random.default_rng(seed+1000)
    free_train, free_held = free
    mix = reference_mix("upper", "cuda")
    marks = {0, min(args.steps, 150), min(args.steps, 450), min(args.steps, 900), args.steps}
    curve, best = {}, float("inf")
    name = f"width-{width}-{seed}"
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    for step in range(args.steps+1):
        if step:
            model.train()
            model_input = extras[(step//4-1)%len(extras)] if step%4 == 0 else aligned[0]
            ids = model_input[2].sample(FRAMES, rng)
            with torch.autocast("cuda", torch.bfloat16):
                frame, change, hold = aligned_cost(encoders[0], model, model_input, ids, silence, mix,
                                                   use_teacher=step%4 == 2)
                cost = frame+.30*change+.14*hold
            if step%5 == 0:
                indices = text_rng.integers(len(free_train), size=2)
                actual = pack([free_train[index] for index in indices])
                frame, change, hold, wave, harmonic = free_cost(encoders[1], model, renderer, actual, mix)
                harmonic_cost = (harmonic-args.harmonic_margin).clamp_min(0.)
                cost = cost+.30*frame+.12*change+.12*hold+.24*wave+.35*harmonic_cost
            optimizer.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        if step not in marks:
            continue
        values = measure(model.eval(), encoders, renderer, aligned, free_held, mix, silence)
        curve[step] = values.tolist()
        score = float(values[0]+.30*values[3]+.24*values[6]+.35*values[7])
        if not np.isfinite(score):
            raise ValueError("Nonfinite spectral context score")
        if step and score < best:
            best, selected = score, step
            config = dict(width=width, weights={k: v.cpu() for k, v in model.state_dict().items()})
            output = args.output/f"{name}.pt"
            tmp = output.with_suffix(".tmp")
            torch.save(dict(state, spectral_context=config), tmp)
            tmp.replace(output)
        print(name, step, [round(v, 5) for v in curve[step]], flush=True)
    return dict(curve=curve, step=selected, seconds=time.monotonic()-start,
                peak_mib=torch.cuda.max_memory_allocated()//2**20,
                parameters=sum(parameter.numel() for parameter in model.parameters()))


def run(args):
    state = torch.load(args.parent, weights_only=True, map_location="cpu")
    cache = torch.load(args.clock, weights_only=True, map_location="cpu", mmap=True)
    fingerprint = digest(args.parent)
    if state.get("vocoder") != "vocos" or "spectral_context" in state or cache["parent"] != fingerprint:
        raise ValueError("Use the unaugmented Vocos parent of the frozen frame cache")
    frame_train, frame_held = cache["groups"]
    free_tracks = [{int(row[0].split("-")[0]) for row in group} for group in (frame_train, frame_held)]
    validation = VALID | free_tracks[1]
    if free_tracks[0] & validation:
        raise ValueError("Text-clock fitting and validation chapters overlap")
    # Keep the already declared, third history fold separate.
    root = WORK/"dash-joins"
    units = json.loads((root/"clause-units.json").read_text())
    tracks = {int(name.split("-")[0]) for name in units}
    selected = {track for track in tracks if track%5 != 2 or track in validation}
    original = features(root, state, validation, selected_tracks=selected)
    extras = [features(folder, state, None, edition) for folder, edition in
              ((args.secret, "secret-agent"), (args.seacole, "seacole"))]
    args.output.mkdir(parents=True)
    encoders = FrozenAcoustics(state, aligned=True), FrozenAcoustics(state)
    renderer = Waveform(state)
    torch.manual_seed(320)
    rng = np.random.default_rng(320)
    aligned = original, [original[-1].sample(FRAMES, rng) for _ in range(20)]
    free_inner = [pack([row]) for row in frame_held[::4]]
    free = frame_train, free_inner
    result = dict(parent=fingerprint, harmonic_margin=args.harmonic_margin,
                  aligned_validation=sorted(validation), free_validation=sorted(free_tracks[1]),
                  base=measure(None, encoders, renderer, aligned, free_inner, reference_mix("upper", "cuda"),
                               state["vocab"]["#"]).tolist(), runs={})
    print("baseline", [round(x, 5) for x in result["base"]], flush=True)
    for width in args.widths:
        for seed in args.seeds:
            name = f"width-{width}-{seed}"
            result["runs"][name] = fit(args, state, encoders, renderer, aligned, extras, free, width, seed)
            (args.output/"results.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "clock", "output", "secret", "seacole"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--widths", nargs="+", type=int, choices=WIDTHS, default=WIDTHS)
    cli.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    cli.add_argument("--steps", type=int, default=1600)
    cli.add_argument("--harmonic-margin", type=float, default=0.)
    args = cli.parse_args()
    if args.steps < 1 or len(set(args.widths)) != len(args.widths) or len(set(args.seeds)) != len(args.seeds):
        cli.error("Use a positive update budget and distinct widths and seeds")
    if not np.isfinite(args.harmonic_margin) or args.harmonic_margin < 0.:
        cli.error("Use a finite nonnegative harmonic margin")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    run(args)
