# SPDX-License-Identifier: GPL-3.0-only
"""Compare projection and late-backbone adaptation of the same Vocos decoder."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from experiments.neural.retime_freeze import panel, split
from experiments.neural.spectral_clock import digest
from experiments.neural.vocoder_reconstruction import load
from experiments.neural.vocos_harmonics import (
    BANDS, aligned_mel, amplitude, batch as harmonic_batch, errors, harmonic_targets, validate,
)
from inference.cli import load_network, vocoder
from inference.models.vocoder import RATE, SIZE, STEP, slaney
from inference.models.vocos_decoder import move_centres

SEEDS = (991, 992)
MIX = (1., .35, .35, .15, .35)


class Tail(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.blocks = deepcopy(decoder.convnext[-2:])
        self.norm = deepcopy(decoder.final_layer_norm)
        self.projection = deepcopy(decoder.out)

    def forward(self, hidden):
        x = hidden.transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        return self.projection(self.norm(x.transpose(1, 2)))


@torch.no_grad()
def trunk(decoder, mel):
    x = decoder.norm(decoder.embed(mel.transpose(1, 2)).transpose(1, 2)).transpose(1, 2)
    for block in decoder.convnext[:-2]:
        x = block(x)
    return x.transpose(1, 2)


def batch(rows, domain):
    *features, _ = harmonic_batch(rows, domain)
    hidden = features[0]
    length = torch.tensor([len(row[1]) for row in rows], device=hidden.device)
    frame = torch.arange(hidden.shape[1], device=hidden.device)
    valid = (frame >= 12) & (frame < length[:, None]-12)
    return *features, valid


@torch.no_grad()
def prepare(args, state, decoder, context, hz):
    window, bank, edges = context
    reader = load_network(state).cuda().eval()
    if hasattr(reader, "prominence"):
        del reader.prominence
    entries = [(key, name, part) for key, name, part, _, _ in panel()
               if 70 <= (part[-1][1]-part[0][0])*RATE/(100*STEP) <= 1000]
    groups = [[], []]
    start = time.monotonic()
    for (key, name, parts), (loaded, audio, mel) in zip(entries, load(entries), strict=True):
        if key != loaded:
            raise ValueError("Unexpected inventory passage order")
        target = amplitude(audio[None], window)[0]
        measured = (target @ bank).clamp_min(1e-5).log()
        requested = aligned_mel(reader, state["vocab"], name, parts, mel)
        inputs = move_centres(torch.cat((mel[None], requested)))
        hidden = trunk(decoder, inputs).half()
        mask, harmonic, weight = harmonic_targets(audio, len(mel), target, hz, edges)
        groups[split(name)].append((hidden, measured, target.clamp_min(.015).log(),
                                    mask.half(), harmonic, weight))
        if sum(map(len, groups)) % 50 == 0:
            print("Prepared", sum(map(len, groups)), "of", len(entries), flush=True)
    report = dict(parent=digest(args.parent), passages=[len(group) for group in groups],
                  audio_seconds=[sum(len(row[1]) for row in group)*STEP/RATE for group in groups],
                  prepare_seconds=time.monotonic()-start)
    return groups, report


def fit(args, state, anchor, mode, seed, train, development, context):
    rng = np.random.default_rng(seed)
    model = deepcopy(anchor)
    model.projection.requires_grad_(True)
    parameters = [{"params": model.projection.parameters(), "lr": .000035}]
    if mode == "backbone":
        model.blocks.requires_grad_(True)
        parameters.append({"params": model.blocks.parameters(), "lr": .00001})
    opt = torch.optim.AdamW(parameters, weight_decay=0., fused=True)
    fit_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    weights = next(model.parameters()).new_tensor(MIX)
    output = args.output/f"{mode}-{seed}.pt"
    curve, best = {}, float("inf")
    ticks = {min(150, args.steps), min(450, args.steps), args.steps}
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, args.steps+1):
        rows = [train[i] for i in rng.integers(len(train), size=3)]
        domain = int(step % 3 != 0)
        values = errors(model, batch(rows, domain), context, anchor)
        loss = values @ weights
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(fit_parameters, 1.)
        opt.step()
        if step not in ticks:
            continue
        measures = validate(model, development, context, anchor)
        curve[step] = measures.tolist()
        score = float(measures.mean(0) @ weights)
        print(mode, seed, step, round(score, 6), [[round(v, 5) for v in row] for row in curve[step]], flush=True)
        if not np.isfinite(score):
            raise ValueError("Nonfinite vocoder score")
        if score < best:
            best, selected = score, step
            updated = dict(state, vocos_projection={k: v.cpu() for k, v in model.projection.state_dict().items()})
            if mode == "backbone":
                updated["vocos_tail"] = {k: v.cpu() for k, v in model.blocks.state_dict().items()}
            temporary = output.with_suffix(".tmp")
            torch.save(updated, temporary)
            temporary.replace(output)
    return dict(curve=curve, selected=selected, seconds=time.monotonic()-start,
                parameters=sum(p.numel() for p in fit_parameters),
                peak_mib=torch.cuda.max_memory_allocated()//2**20)


def run(args):
    state = torch.load(args.parent, map_location="cpu", weights_only=True)
    if state.get("vocoder") != "vocos" or any(k in state for k in ("vocos_tail", "vocos_input_adapter")):
        raise ValueError("Expected a Vocos parent with the original backbone and input layout")
    decoder = vocoder("cuda", state).network.requires_grad_(False)
    anchor = Tail(decoder).cuda().eval().requires_grad_(False)
    hz = torch.fft.rfftfreq(SIZE, 1/RATE, device="cuda")
    edges = np.searchsorted(hz.cpu().numpy(), BANDS).tolist()
    context = (decoder.window, slaney().cuda(), edges)
    (train, held), report = prepare(args, state, decoder, context, hz)
    print(report, flush=True)
    held.sort(key=lambda row: len(row[1]))
    groups = [[batch(held[j:j+4], domain) for j in range(0, len(held), 4)] for domain in (0, 1)]
    report["baseline"] = validate(anchor, groups, context, anchor).tolist()
    report["fits"] = {}
    print("Baseline", report["baseline"], flush=True)
    args.output.mkdir(parents=True)
    for seed in SEEDS:
        for mode in ("projection", "backbone"):
            report["fits"][f"{mode}-{seed}"] = fit(args, state, anchor, mode, seed, train, groups, context)
            (args.output/"results.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--steps", type=int, default=900)
    args = cli.parse_args()
    if args.steps < 1 or args.output.exists():
        cli.error("A positive update budget and unused output path are required")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    run(args)
