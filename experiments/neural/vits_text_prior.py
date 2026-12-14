# SPDX-License-Identifier: GPL-3.0-only
"""Fit the VITS prior mean through a frozen decoder on two speech clocks."""

import argparse
import csv
from functools import partial
from hashlib import sha256
import json
from pathlib import Path, PosixPath
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from experiments.neural.spectral_clock import digest
from experiments.neural.vits_coverage_diagnostics import read_inputs
from inference.models.vocoder import RATE
from training.corpus.corpus_split import EXCLUDED
from training.corpus.splits import VALID

ARMS = ("latent", "aligned-wave", "text-wave")
SEEDS = (921, 922)
BATCH_SIZE = 4


def order(value):
    return sha256(f"vits-text-prior-v1:{value}".encode()).digest()


def inventory(data, fitting_limit, validation_limit):
    manifest = json.loads((data/"inventory.json").read_text())
    with (data/"train.csv").open(encoding="utf-8", newline="") as handle:
        table = list(csv.reader(handle, delimiter="|"))
    if manifest["sample_rate"] != RATE or len(table) != len(manifest["train"]):
        raise ValueError("Expected a checked VITS inventory and training table")
    books = {}
    seen = set()
    for number, (entry, row) in enumerate(zip(manifest["train"], table, strict=True), 1):
        key, track, text = (entry[field] for field in ("id", "track", "text"))
        if key in seen or track in EXCLUDED or track in VALID or row != [f"{key}.wav", text]:
            raise ValueError(f"Unexpected inventory entry {key}")
        seen.add(key)
        books.setdefault(track//100, []).append((number, entry))
    if set(books) != {0, 1, 2, 3, 5, 7}:
        raise ValueError("Expected the six inventory books")
    folds = [[], []]
    for book, rows in sorted(books.items()):
        tracks = sorted({entry["track"] for _, entry in rows}, key=order)
        validation = set(tracks[:2])
        ranked = sorted(rows, key=lambda row: order(row[1]["id"]))
        folds[0].extend([row for row in ranked if row[1]["track"] not in validation][:fitting_limit])
        inner = [row for row in ranked if row[1]["track"] in validation][:validation_limit]
        if not inner:
            raise ValueError(f"No inner validation excerpts from book {book}")
        folds[1].extend(inner)
    return folds


def resample_targets(spectrum, original, predicted):
    """Interpolate within each matched token on the predicted clock."""
    token = torch.arange(len(predicted), device=predicted.device).repeat_interleave(predicted)
    starts = (predicted.cumsum(0)-predicted)[token]
    phase = (torch.arange(len(token), device=token.device)-starts+.5)/predicted[token]
    sizes = original[token]
    position = (phase*sizes-.5).clamp_min(0).minimum(sizes-1)
    before = position.floor().long()
    after = (before+1).minimum(sizes-1)
    offset = (original.cumsum(0)-original)[token]
    return spectrum[:, offset+before].lerp(spectrum[:, offset+after], position-before)


def load_model(checkpoint):
    from piper_tts.train.vits.lightning import VitsModel

    with torch.serialization.safe_globals([PosixPath]):
        reader = VitsModel.load_from_checkpoint(str(checkpoint), map_location="cpu", weights_only=True)
    if reader.model_g.n_speakers != 1 or reader.hparams.sample_rate != RATE:
        raise ValueError("Expected single-speaker VITS at 22.05 kHz")
    return reader.cuda().eval().requires_grad_(False)


def mel_args(config):
    return (config.filter_length, config.mel_channels, config.sample_rate, config.hop_length,
            config.win_length, config.mel_fmin, config.mel_fmax)


@torch.no_grad()
def freeze_passage(reader, audio, spec, ids, seed):
    from piper_tts.train.vits.mel_processing import mel_spectrogram_torch

    audio, spec, ids = audio.cuda(), spec.cuda(), ids.cuda()
    text_length = torch.tensor([ids.size(-1)], device=ids.device)
    audio_length = torch.tensor([spec.size(-1)], device=ids.device)
    net = reader.model_g
    hidden, mean, _, text_mask = net.enc_p(ids, text_length)

    torch.manual_seed(seed)
    _, _, attention, _, _, wave_mask, (_, _, _, _, posterior, _) = net(ids, text_length, spec, audio_length)
    aligned = attention[0, 0].argmax(-1)
    reference_counts = attention[0, 0].sum(0).long()
    if net.use_sdp:
        logw = net.dp(hidden, text_mask, reverse=True, noise_scale=0.)
    else:
        logw = net.dp(hidden, text_mask)
    predicted_counts = (logw.exp()*text_mask).ceil()[0, 0].long()
    if (reference_counts < 1).any() or (predicted_counts < 1).any():
        raise ValueError("Expected a positive span per token on both clocks")
    text_clock = torch.arange(ids.size(-1), device=ids.device).repeat_interleave(predicted_counts)
    latent_target = net.flow(posterior, wave_mask)[0]
    mel = mel_spectrogram_torch(audio, *mel_args(reader.hparams))[0]
    if latent_target.size(-1) != mel.size(-1) or len(aligned) != mel.size(-1):
        raise ValueError("Recorded clocks differ")
    predicted_mel = resample_targets(mel, reference_counts, predicted_counts)
    fields = dict(hidden=hidden[0].T, mean=mean[0].T, aligned=aligned, text=text_clock,
                  latent=latent_target.T, recorded_mel=mel.T, predicted_mel=predicted_mel.T)
    return {key: value.cpu().contiguous() for key, value in fields.items()}


def prepare(args):
    start = time.monotonic()
    reader = load_model(args.parent)
    groups = []
    for fold, rows in enumerate(inventory(args.data, args.fitting_per_book, args.validation_per_book)):
        group = []
        for number, entry in rows:
            inputs = read_inputs(args.data, args.piper_cache, number, entry)
            tensors = freeze_passage(reader, *inputs, seed=92100+number)
            group.append(dict(id=entry["id"], track=entry["track"], **tensors))
            if len(group)%100 == 0:
                print("Prepared", fold, len(group), "of", len(rows), flush=True)
        groups.append(group)
    if {row["track"] for row in groups[0]} & {row["track"] for row in groups[1]}:
        raise ValueError("Validation chapters overlap fitting")
    torch.save(dict(parent=digest(args.parent), source=digest(args.data/"inventory.json"),
                    folds=groups, seconds=time.monotonic()-start), args.output)
    print("Prepared", [len(g) for g in groups], "passages in", round(time.monotonic()-start, 2), "s", flush=True)


def padded(items):
    lengths = torch.tensor([len(item) for item in items], device=items[0].device)
    values = pad_sequence(items, batch_first=True)
    times = torch.arange(values.size(1), device=values.device)
    return values, times < lengths[:, None]


def waveform_losses(reader, means, targets, *, measure=None):
    from piper_tts.train.vits.mel_processing import mel_spectrogram_torch

    features, mask = padded(means)
    masked = mask[:, None].to(features.dtype)
    latent = reader.model_g.flow(features.transpose(1, 2), masked, reverse=True)
    wave = reader.model_g.dec(latent*masked).squeeze(1)
    prediction = mel_spectrogram_torch(wave, *mel_args(reader.hparams)).transpose(1, 2)
    expected, _ = padded(targets)
    if prediction.shape != expected.shape:
        raise ValueError("Decoded and target Mel clocks differ")
    # Leave the last eight frames outside the loss because convolutional
    # context beyond an utterance differs between padded and single renders.
    times = torch.arange(mask.size(1), device=mask.device)
    valid = mask & (times >= 8) & (times < mask.sum(-1, keepdim=True)-8)
    diff = (prediction-expected).abs().mean(-1)
    mel = ((diff*valid).sum(1)/valid.sum(1).clamp_min(1)).mean()
    return (mel, *measure(wave, valid)) if measure is not None else (mel,)


def mel_loss(reader, means, targets):
    return waveform_losses(reader, means, targets)[0]


def losses(reader, correction, rows, clocks, *, detail=None):
    changes = [correction(row["hidden"]) for row in rows]
    means = [row["mean"]+change for row, change in zip(rows, changes, strict=True)]
    latent = torch.stack([F.smooth_l1_loss(mean[row["aligned"]], row["latent"], beta=.5)
                          for row, mean in zip(rows, means, strict=True)]).mean()
    drift = torch.stack([change.square().mean() for change in changes]).mean()
    values = [latent, drift]
    waveform_detail = partial(detail, rows=rows) if detail is not None else None
    for clock in clocks:
        targets = "recorded_mel" if clock == "aligned" else "predicted_mel"
        frames = [mean[row[clock]] for row, mean in zip(rows, means, strict=True)]
        measure = waveform_detail if clock == "text" else None
        values.extend(waveform_losses(reader, frames, [row[targets] for row in rows], measure=measure))
    return torch.stack(values)


@torch.no_grad()
def measure(reader, correction, inner):
    return torch.stack([losses(reader, correction, rows, ("aligned", "text")) for rows in inner]).mean(0)


@torch.no_grad()
def save(parent, correction, output, *, decoder=None):
    with torch.serialization.safe_globals([PosixPath]):
        checkpoint = torch.load(parent, map_location="cpu", weights_only=True, mmap=True)
    projection = "model_g.enc_p.proj."
    state = checkpoint["state_dict"]
    for name, offset in correction.state_dict().items():
        key = projection+name
        weights = state[key].clone()
        if name == "weight":
            offset = offset.unsqueeze(-1)
        if weights.size(0) != offset.size(0)*2:
            raise ValueError("Expected concatenated prior mean and log scale")
        weights[:len(offset)] += offset.cpu()
        state[key] = weights
    if decoder is not None:
        for name, parameter in decoder.named_parameters():
            if parameter.requires_grad:
                state[f"model_g.dec.{name}"] = parameter.cpu()
    keep = ("state_dict", "hyper_parameters", "pytorch-lightning_version", "hparams_name")
    temporary = output.with_suffix(".tmp")
    torch.save({key: checkpoint[key] for key in keep if key in checkpoint}, temporary)
    temporary.replace(output)


def fit(reader, fitting, inner, parent, output, arm, seed, steps):
    start = time.monotonic()
    generator = np.random.default_rng(seed)
    width = fitting[0]["hidden"].size(1)
    channels = fitting[0]["mean"].size(1)
    correction = nn.Linear(width, channels, device="cuda")
    nn.init.zeros_(correction.weight)
    nn.init.zeros_(correction.bias)
    opt = torch.optim.AdamW(correction.parameters(), lr=.0005, fused=True)
    clocks = {"latent": (), "aligned-wave": ("aligned",), "text-wave": ("text",)}[arm]
    curve = {0: measure(reader, correction, inner).tolist()}
    best, selected = float("inf"), None
    for step in range(1, steps+1):
        draws = generator.integers(len(fitting), size=BATCH_SIZE)
        values = losses(reader, correction, [fitting[i] for i in draws], clocks)
        loss = .12*values[1]+(values[2]+.25*values[0] if clocks else values[0])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(correction.parameters(), 1.)
        opt.step()
        if step not in (min(60, steps), min(160, steps), steps):
            continue
        check = measure(reader, correction, inner)
        curve[step] = check.tolist()
        score = float(check[3]+.2*check[2])
        if not np.isfinite(score):
            raise ValueError("Nonfinite inner cost")
        if score < best:
            best, selected = score, step
            save(parent, correction, output)
        print(arm, seed, step, [round(v, 5) for v in curve[step]], flush=True)
    return dict(step=selected, curve=curve, seconds=time.monotonic()-start,
                parameters=sum(p.numel() for p in correction.parameters()))


def train(args):
    reader = load_model(args.parent)
    cache = torch.load(args.cache, map_location="cpu", weights_only=True)
    if cache["parent"] != digest(args.parent):
        raise ValueError("Cached alignments need this exact parent")
    args.output.mkdir(parents=True)
    folds = []
    for fold in cache["folds"]:
        folds.append([{key: v.cuda() if isinstance(v, torch.Tensor) else v for key, v in row.items()}
                      for row in fold])
    fitting, validation = folds
    inner = [validation[start:start+BATCH_SIZE] for start in range(0, len(validation), BATCH_SIZE)]
    results = dict(parent=cache["parent"], fits={}, preparation_seconds=cache["seconds"])
    for arm in args.arms:
        for seed in args.seeds:
            name = f"{arm}-{seed}"
            results["fits"][name] = fit(reader, fitting, inner, args.parent, args.output/f"{name}.ckpt",
                                        arm, seed, args.steps)
            results["peak_mib"] = torch.cuda.max_memory_allocated()//2**20
            (args.output/"results.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    cache = commands.add_parser("prepare", help="Freeze the inventory alignment and predicted clock")
    cache.add_argument("parent", type=Path)
    cache.add_argument("data", type=Path)
    cache.add_argument("piper_cache", type=Path)
    cache.add_argument("output", type=Path)
    cache.add_argument("--fitting-per-book", type=int, default=160)
    cache.add_argument("--validation-per-book", type=int, default=8)
    cache.set_defaults(run=prepare)
    fit_parser = commands.add_parser("fit", help="Fit an additive correction folded into the prior projection")
    fit_parser.add_argument("parent", type=Path)
    fit_parser.add_argument("cache", type=Path)
    fit_parser.add_argument("output", type=Path)
    fit_parser.add_argument("--steps", type=int, default=300)
    fit_parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    fit_parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    fit_parser.set_defaults(run=train)
    args = cli.parse_args()
    if args.run is prepare and min(args.fitting_per_book, args.validation_per_book) < 1:
        cli.error("Use positive per-book counts")
    if args.run is train and (args.steps < 1 or len(set(args.arms)) != len(args.arms)
                              or len(set(args.seeds)) != len(args.seeds)):
        cli.error("Use a positive update count and distinct arms and seeds")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    args.run(args)
