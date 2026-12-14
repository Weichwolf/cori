# SPDX-License-Identifier: GPL-3.0-only
"""Supervise VITS pitch through the waveform while preserving learned durations."""

import argparse
import json
from pathlib import Path, PosixPath
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.neural.inflection_ceiling import track
from experiments.neural.spectral_clock import digest
from experiments.neural.vits_clock_acoustics import (
    BATCH_SIZE, PROJECTION, assess, decoder_parameters, reconstruction,
)
from experiments.neural.vits_text_prior import load_model, losses, padded, resample_targets, save
from experiments.neural.vits_waveform_detail import (
    HOP, MAX_LAG, MIN_LAG, MIN_MEAN_SQUARE, STRONG_LOG_ODDS,
    autocorrelation, checked_audio, detail_errors, frame_mean, inventory_audio,
)
from inference.models.vocoder import RATE

ARMS = ("control", "pitch", "pitch-motion")
SEEDS = (951, 952)
MOTION_HOPS = 6


def pitch_distribution(correlation):
    """Score possible fundamentals after discounting plausible shorter periods."""
    lags = torch.arange(MIN_LAG, MAX_LAG+1, device=correlation.device)
    shorter = []
    for order in (2, 3):
        before = lags//order
        after = before+1
        shorter.append(correlation[..., before].lerp(correlation[..., after], (lags % order)/order))
    competing = torch.maximum(*shorter)
    score = correlation[..., MIN_LAG:]-.65*(competing-.38).clamp_min(0)
    return (score/.065).log_softmax(dim=-1), (RATE/lags/200).log2()


def pitch_detail(wave, valid, *, rows):
    correlation = autocorrelation(wave, minimum=0)
    base = detail_errors(wave, valid, rows=rows, correlation=correlation[..., MIN_LAG:])
    target, _ = padded([row["waveform_pitch"] for row in rows])
    detail, _ = padded([row["waveform_detail"] for row in rows])
    voiced = valid & (target[..., 1] >= .99) & (detail[..., 0] >= STRONG_LOG_ODDS)
    voiced &= detail[..., 1] >= MIN_MEAN_SQUARE
    log_distribution, log_pitch = pitch_distribution(correlation)
    expected_pitch = target[..., 0]
    target_distribution = (-.5*((expected_pitch[..., None]-log_pitch)/.035).square()).softmax(dim=-1)
    expected_nll = -(target_distribution*log_distribution).sum(-1)
    predicted_pitch = (log_distribution.exp()*log_pitch).sum(-1)
    error = predicted_pitch-expected_pitch
    motion = error[:, MOTION_HOPS:]-error[:, :-MOTION_HOPS]
    connected = F.avg_pool1d(voiced[:, None].float(), MOTION_HOPS+1, stride=1)[:, 0] >= .999
    motion_loss = F.smooth_l1_loss(motion, torch.zeros_like(motion), beta=.08, reduction="none")
    return (*base, frame_mean(expected_nll, voiced), frame_mean(motion_loss, connected),
            frame_mean(error.abs(), voiced))


@torch.no_grad()
def prepare(args):
    cache = torch.load(args.cache, map_location="cpu", weights_only=True, mmap=True)
    entries = inventory_audio(args.inventory, cache)
    folds = []
    for rows in cache["folds"]:
        labels = {}
        for row in rows:
            pcm = checked_audio(args.inventory, row, entries[row["id"]])
            times = (np.arange(len(row["aligned"]))+.5)*HOP/RATE
            hz = track(pcm, RATE, times, 500)
            voiced = (hz >= 88) & (hz <= 415)
            log_pitch = np.where(voiced, np.log2(hz.clip(min=1)/200), 0.)
            values = torch.from_numpy(np.stack((log_pitch, voiced))).float()
            tokens = len(row["hidden"])
            labels[row["id"]] = resample_targets(
                values, row["aligned"].bincount(minlength=tokens),
                row["text"].bincount(minlength=tokens)).T.contiguous()
        folds.append(labels)
        print(len(labels), "passages;", sum(int((label[:, 1] >= .99).sum()) for label in labels.values()),
              "mapped voiced frames before waveform filtering", flush=True)
    torch.save(dict(source=digest(args.cache), folds=folds), args.output)


def checked_folds(args):
    fingerprint = digest(args.cache)
    cache = torch.load(args.cache, map_location="cpu", weights_only=True, mmap=True)
    if cache["parent"] != digest(args.parent):
        raise ValueError("Pitch continuation needs the exact timing parent")
    reader = load_model(args.warm)
    decoder = decoder_parameters(reader)
    trainable = {id(param) for param in decoder}
    allowed = {f"model_g.dec.{name}" for name, p in reader.model_g.dec.named_parameters()
               if id(p) in trainable}
    with torch.serialization.safe_globals([PosixPath]):
        parent = torch.load(args.parent, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
        warm = torch.load(args.warm, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    if reader.hparams.hop_length != HOP or parent.keys() != warm.keys():
        raise ValueError("Warm continuation needs matching VITS architecture and hop size")
    for name in parent.keys()-allowed:
        before, after = parent[name], warm[name]
        if name.startswith(PROJECTION):
            before, after = before.chunk(2)[1], after.chunk(2)[1]
        if not torch.equal(before, after):
            raise ValueError(f"Warm continuation changes frozen weights at {name}")

    for field, path in (("waveform_detail", args.detail), ("waveform_pitch", args.pitch)):
        labels = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if labels["source"] != fingerprint:
            raise ValueError(f"{field} needs the same learned duration cache")
        for rows, fold in zip(cache["folds"], labels["folds"], strict=True):
            if {row["id"] for row in rows} != fold.keys():
                raise ValueError(f"{field} inventory differs")
            for row in rows:
                row[field] = fold[row["id"]]
    with torch.no_grad():
        for rows in cache["folds"]:
            for row in rows:
                for key, value in row.items():
                    if isinstance(value, torch.Tensor):
                        row[key] = value.cuda()
                mean, _ = reader.model_g.enc_p.proj(row["hidden"].T[None]).chunk(2, dim=1)
                row["mean"] = mean[0].T.contiguous()
    return cache["folds"]


def fit(args, fitting, inner, arm, seed):
    since = time.monotonic()
    reader = load_model(args.warm)
    rng = np.random.default_rng(seed)
    correction = nn.Linear(fitting[0]["hidden"].size(1), fitting[0]["mean"].size(1), device="cuda")
    nn.init.zeros_(correction.weight)
    nn.init.zeros_(correction.bias)
    prior, decoder = list(correction.parameters()), decoder_parameters(reader)
    optimizer = torch.optim.AdamW([{"params": prior, "lr": .00020},
                                   {"params": decoder, "lr": .000025}], fused=True)
    curve = {0: assess(reader, correction, inner, pitch_detail).tolist()}
    best, selected = float("inf"), None
    for step in range(1, args.steps+1):
        rows = [fitting[index] for index in rng.integers(len(fitting), size=BATCH_SIZE)]
        latent, drift, mel, balance, peaks, pitch, motion, _ = losses(
            reader, correction, rows, ("text",), detail=pitch_detail)
        objective = mel+.25*latent+.20*drift+.35*reconstruction(reader, rows)+.08*balance+.12*peaks
        if arm != "control":
            objective = objective+.045*pitch
        if arm == "pitch-motion":
            objective = objective+.22*motion
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        nn.utils.clip_grad_norm_(prior+decoder, 1.)
        optimizer.step()
        if step in {min(50, args.steps), min(100, args.steps), args.steps}:
            check = assess(reader, correction, inner, pitch_detail)
            curve[step] = check.tolist()
            score = float(check[3]+.2*check[2]+.15*check[4]+.08*check[5]+.12*check[6]
                          +.045*check[7]+.22*check[8])
            if not np.isfinite(score):
                raise ValueError("Nonfinite pitch objective")
            if score < best:
                best, selected = score, step
                save(args.warm, correction, args.output/f"{arm}-{seed}.ckpt", decoder=reader.model_g.dec)
            print(arm, seed, step, [round(value, 5) for value in curve[step]], flush=True)
    return dict(step=selected, curve=curve, seconds=time.monotonic()-since)


def train(args):
    args.output.mkdir(parents=True)
    fitting, validation = checked_folds(args)
    inner = [validation[k:k+BATCH_SIZE] for k in range(0, len(validation), BATCH_SIZE)]
    result = dict(parent=digest(args.warm), fits={})
    for arm in args.arms:
        for seed in args.seeds:
            result["fits"][f"{arm}-{seed}"] = fit(args, fitting, inner, arm, seed)
            result["peak_mib"] = torch.cuda.max_memory_allocated()//2**20
            (args.output/"results.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(required=True)
    stage = stages.add_parser("prepare")
    for name in ("inventory", "cache", "output"):
        stage.add_argument(name, type=Path)
    stage.set_defaults(run=prepare)
    stage = stages.add_parser("fit")
    for name in ("parent", "warm", "cache", "detail", "pitch", "output"):
        stage.add_argument(name, type=Path)
    stage.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    stage.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    stage.add_argument("--steps", type=int, default=150)
    stage.set_defaults(run=train)
    args = cli.parse_args()
    if args.run is train and (args.steps < 1 or len(set(args.arms)) != len(args.arms)
                              or len(set(args.seeds)) != len(args.seeds)):
        cli.error("Use positive updates and distinct arms and seeds")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    args.run(args)
