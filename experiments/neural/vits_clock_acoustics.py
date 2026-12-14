# SPDX-License-Identifier: GPL-3.0-only
"""Adapt VITS acoustics at a fixed learned duration prediction."""

import argparse
import json
from pathlib import Path, PosixPath
import time

import numpy as np
import torch
from torch import nn

from experiments.neural.spectral_clock import digest
from experiments.neural.vits_text_prior import (
    load_model, losses, mel_loss, resample_targets, save,
)
from experiments.neural.vits_waveform_detail import HOP, detail_errors

ARMS = ("prior", "joint", "anchored")
DETAIL_ARMS = ("periodic", "periodic-transient")
SEEDS = (941, 942)
BATCH_SIZE = 3
PROJECTION = "model_g.enc_p.proj."
DURATION = "model_g.dp."


def verify_shared_acoustics(original, current):
    source = {name for name in original if not name.startswith(DURATION)}
    target = {name for name in current if not name.startswith(DURATION)}
    if source != target:
        raise ValueError("Architecture outside the duration predictor changed")
    for name in source:
        before, after = original[name], current[name]
        if name.startswith(PROJECTION):
            cut = before.size(0)//2
            before, after = before[cut:], after[cut:]
        if not torch.equal(before, after):
            raise ValueError(f"Original alignment features differ at {name}")


@torch.no_grad()
def apply_clock(reader, row):
    hidden = row["hidden"].T[None].cuda()
    net = reader.model_g
    mask = torch.ones_like(hidden[:, :1])
    mean, _ = net.enc_p.proj(hidden).chunk(2, dim=1)
    counts = (net.dp(hidden, mask).exp()*mask).ceil()[0, 0].long()
    reference = row["aligned"].cuda().bincount(minlength=counts.numel())
    if (counts < 1).any() or (reference < 1).any() or len(reference) != len(counts):
        raise ValueError(f"Missing token in an inventory clock for {row['id']}")
    text = torch.arange(len(counts), device=counts.device).repeat_interleave(counts)
    target = resample_targets(row["recorded_mel"].T.cuda(), reference, counts)
    return dict(row, mean=mean[0].T.cpu().contiguous(), text=text.cpu(),
                predicted_mel=target.T.cpu().contiguous())


def prepare(args):
    since = time.monotonic()
    cache = torch.load(args.alignments, map_location="cpu", weights_only=True, mmap=True)
    if digest(args.alignment_parent) != cache["parent"]:
        raise ValueError("Expected the exact source checkpoint of the cached alignments")
    with torch.serialization.safe_globals([PosixPath]):
        start = torch.load(args.alignment_parent, map_location="cpu", weights_only=True, mmap=True)
        end = torch.load(args.parent, map_location="cpu", weights_only=True, mmap=True)
    verify_shared_acoustics(start["state_dict"], end["state_dict"])
    reader = load_model(args.parent)
    if reader.model_g.use_sdp:
        raise ValueError("Expected the fitted deterministic timing predictor")
    folds = [[apply_clock(reader, row) for row in group] for group in cache["folds"]]
    elapsed = time.monotonic()-since
    torch.save(dict(folds=folds, parent=digest(args.parent), alignment_parent=cache["parent"],
                    source=cache["source"], seconds=elapsed), args.output)
    for group in folds:
        print("Prepared", len(group), "passages from", len({row["track"] for row in group}), "chapters",
              "reference", sum(len(row["aligned"]) for row in group),
              "predicted", sum(len(row["text"]) for row in group), "frames", flush=True)
    print("Preparation seconds", round(elapsed, 2), flush=True)


def decoder_parameters(reader):
    decoder = reader.model_g.dec
    stages = [*decoder.ups[-2:], *decoder.resblocks[-2*decoder.num_kernels:], decoder.conv_post]
    for layer in stages:
        layer.requires_grad_(True)
    return [param for layer in stages for param in layer.parameters()]


def reconstruction(reader, rows):
    return mel_loss(reader, [row["latent"] for row in rows], [row["recorded_mel"] for row in rows])


@torch.no_grad()
def assess(reader, correction, inner, detail=None):
    values = []
    for rows in inner:
        spectral = losses(reader, correction, rows, ("aligned", "text"), detail=detail)
        values.append(torch.cat((spectral[:4], reconstruction(reader, rows)[None], spectral[4:])))
    return torch.stack(values).mean(0)


def fit(args, fitting, inner, arm, seed):
    reader = load_model(args.parent)
    since = time.monotonic()
    rng = np.random.default_rng(seed)
    width = fitting[0]["hidden"].size(1)
    channels = fitting[0]["mean"].size(1)
    correction = nn.Linear(width, channels, device="cuda")
    nn.init.zeros_(correction.weight)
    nn.init.zeros_(correction.bias)
    head = list(correction.parameters())
    groups = [{"params": head, "lr": .00035}]
    decoder = []
    if arm != "prior":
        decoder = decoder_parameters(reader)
        groups.append({"params": decoder, "lr": .00006})
    opt = torch.optim.AdamW(groups, fused=True)
    detail = detail_errors if args.waveform_detail is not None else None
    if detail is not None and reader.hparams.hop_length != HOP:
        raise ValueError("Waveform targets require the 256-sample decoder hop")
    curve = {0: assess(reader, correction, inner, detail).tolist()}
    selected, best = None, float("inf")
    output = args.output/f"{arm}-{seed}.ckpt"
    for step in range(1, args.steps+1):
        rows = [fitting[index] for index in rng.integers(len(fitting), size=BATCH_SIZE)]
        values = losses(reader, correction, rows, ("text",), detail=detail)
        latent, drift, spectrum = values[:3]
        objective = spectrum+.25*latent+.12*drift
        if arm in ("anchored", *DETAIL_ARMS):
            objective = objective+.35*reconstruction(reader, rows)
        if arm in DETAIL_ARMS:
            objective = objective+.08*values[3]
        if arm == "periodic-transient":
            objective = objective+.12*values[4]
        opt.zero_grad(set_to_none=True)
        objective.backward()
        nn.utils.clip_grad_norm_(head+decoder, 1.)
        opt.step()
        if step not in (min(50, args.steps), min(120, args.steps), args.steps):
            continue
        values = assess(reader, correction, inner, detail)
        curve[step] = values.tolist()
        score = float(values[3]+.2*values[2]+.15*values[4])
        if detail is not None:
            score += float(.08*values[5]+.12*values[6])
        if not np.isfinite(score):
            raise ValueError("Nonfinite internal objective")
        if score < best:
            selected, best = step, score
            save(args.parent, correction, output, decoder=reader.model_g.dec if decoder else None)
        print(arm, seed, step, [round(float(value), 5) for value in values], flush=True)
    return dict(step=selected, curve=curve, seconds=time.monotonic()-since,
                prior_parameters=sum(v.numel() for v in head),
                decoder_parameters=sum(v.numel() for v in decoder))


def train(args):
    args.output.mkdir(parents=True)
    cache = torch.load(args.cache, map_location="cpu", weights_only=True, mmap=True)
    if cache["parent"] != digest(args.parent):
        raise ValueError("Cache and learned-duration reader differ")
    if args.waveform_detail is not None:
        detail = torch.load(args.waveform_detail, map_location="cpu", weights_only=True, mmap=True)
        if detail["source"] != digest(args.cache):
            raise ValueError("Waveform detail needs the exact learned duration cache")
        for rows, targets in zip(cache["folds"], detail["folds"], strict=True):
            if {row["id"] for row in rows} != targets.keys():
                raise ValueError("Waveform detail inventory differs")
            for row in rows:
                row["waveform_detail"] = targets[row["id"]]
    fitting, validation = [[{key: value.cuda() if isinstance(value, torch.Tensor) else value
                            for key, value in row.items()} for row in group]
                           for group in cache["folds"]]
    inner = [validation[k:k+BATCH_SIZE] for k in range(0, len(validation), BATCH_SIZE)]
    result = dict(parent=cache["parent"], preparation_seconds=cache["seconds"], fits={})
    for arm in args.arms:
        for seed in args.seeds:
            result["fits"][f"{arm}-{seed}"] = fit(args, fitting, inner, arm, seed)
            result["peak_mib"] = torch.cuda.max_memory_allocated()//2**20
            (args.output/"results.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    stage = commands.add_parser("prepare", help="Rebind frozen inventory alignments to the learned clock")
    for name in ("parent", "alignment_parent", "alignments", "output"):
        stage.add_argument(name, type=Path)
    stage.set_defaults(run=prepare)
    stage = commands.add_parser("fit", help="Fit the acoustic prior and selected decoder layers")
    for name in ("parent", "cache", "output"):
        stage.add_argument(name, type=Path)
    stage.add_argument("--steps", type=int, default=210)
    stage.add_argument("--arms", nargs="+", choices=(*ARMS, *DETAIL_ARMS), default=ARMS)
    stage.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    stage.add_argument("--waveform-detail", type=Path)
    stage.set_defaults(run=train)
    args = cli.parse_args()
    if args.run is train and (args.steps < 1 or len(set(args.arms)) != len(args.arms)
                              or len(set(args.seeds)) != len(args.seeds)):
        cli.error("Use positive updates and distinct arms and seeds")
    if args.run is train and set(args.arms).intersection(DETAIL_ARMS) and args.waveform_detail is None:
        cli.error("Waveform arms require --waveform-detail")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    args.run(args)
