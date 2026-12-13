#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit global constrained MIDI decoder costs on disjoint inventory readings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import multiprocessing
from pathlib import Path

import numpy as np

from experiments.archive.bank import RATE
from experiments.archive.book_cases import early_releases
from training.corpus.alignment_io import load_pcm
from experiments.archive.midi_speech import play_notes, note_messages
from experiments.archive.playback_contract import playback_patch
from experiments.archive.prosody_probe import select
from experiments.archive.speech import Voice, compile_voice, pcm_file, read_voice
from inference.frontend.lexicon import read_lexicon

# Lower bound, baseline and upper bound in the actual decoder's units.
PARAMETERS = {
    "span_weight": (0., 0., 2.5),
    "link_weight": (0., 0., 1.5),
    "duration_scale": (.85, 1.1, 1.45),
    "selection_pitch": (0., .45, 1.),
    "pitch_strength": (.55, .9, 1.2),
    "pitch_span": (.8, 1.3, 1.8),
    "pitch_feedback": (.1, .7, 1.),
    "interior_ms": (0., 14., 50.),
    "word_clock": (.05, .45, 1.),
    "glide_ms": (1., 3., 6.),
}


def initialize(directory):
    global voice, patch, units, bank_dir
    bank_dir = directory
    bank = read_voice(directory)
    voice = Voice(bank, read_lexicon(directory/"pronunciation.dict"))
    patch = playback_patch(bank)
    units = {u["file"]: u for u in patch["units"]}


def decode(job):
    params, text = job
    voice.expression.model.update(params)
    score = compile_voice(text, voice, bank_dir)
    replay = play_notes(note_messages(score), patch)
    if early_releases(replay, units):
        return None
    return replay


def mel(samples):
    """Level-normalized 48-band trajectories on a normalized passage clock."""
    import torch
    import torch.nn.functional as F

    x = samples.float()
    x = x / x.square().mean().clamp_min(1.).sqrt()
    spectrum = torch.stft(x, 2048, 441, 1100, torch.hann_window(1100, device=x.device),
                          return_complex=True)
    freq = torch.linspace(0, RATE/2, 1025, device=x.device)
    scale = torch.log1p(freq/700)
    step = np.log1p(8500/700)/49
    bands = torch.arange(1, 49, device=x.device)
    filters = (1-(scale[None, :]/step-bands[:, None]).abs()).clamp_min(0)
    db = 10*torch.log10((filters @ spectrum.abs().square()).clamp_min(.1))
    return F.interpolate(db[None], size=256, mode="linear", align_corners=False)[0].T.contiguous()


def loss(predicted, target, duration_ratio):
    """Symmetric nearest-frame cost with displacement and time-scale penalties."""
    import torch
    ticks = torch.arange(256, device=target.device)
    distance = torch.cdist(predicted, target, p=1)/target.shape[1]
    distance += .18*(ticks[:, None]-ticks[None, :]).abs()
    local = (distance.amin(-1).mean(-1)+distance.amin(-2).mean(-1))/2
    slope = (predicted.diff(dim=-2).abs().mean((-1,-2))-target.diff(dim=-2).abs().mean()).abs()
    return local + .5*slope + 5*duration_ratio.log().abs()


def evaluate(pool, osc, rows, candidates, targets):
    import torch

    costs = []
    for (row, _, _), (goal, length) in zip(rows, targets, strict=True):
        decoded = list(pool.map(decode, [(c, row["text"]) for c in candidates]))
        valid = [i for i, s in enumerate(decoded) if s is not None]
        scores = torch.full((len(candidates),), float("inf"), device="cuda")
        if valid:
            batch = osc.prepare([decoded[i] for i in valid])
            audio = batch.render()
            features = torch.stack([mel(audio[segment]) for segment in batch.slices])
            ratios = torch.tensor([decoded[i]["frames"]/length for i in valid], device="cuda")
            scores[valid] = loss(features, goal, ratios)
        costs.append(scores)
    return torch.stack(costs).mean(0).cpu().numpy()


def run(corpus, directory, output, jobs, rounds, population):
    from experiments.archive.gpu_synth import Oscillator, cuda
    bank = read_voice(directory)
    rows = list(select(corpus, bank, read_lexicon(directory/"pronunciation.dict"), 12))
    patch = playback_patch(bank)
    osc = Oscillator(patch, partial(pcm_file, directory, raw=True))
    cache, targets = {}, []
    for row, _, _ in rows:
        start = round(row["offset_seconds"]*RATE)
        length = round(row["duration"]*RATE)
        audio = load_pcm(corpus/"decoded", row["track"], cache)
        targets.append((mel(cuda(audio[start:start+length].copy())), length))
    rng = np.random.default_rng(927)
    low, baseline, high = np.array(list(PARAMETERS.values())).T
    baseline = np.array([bank["phrase_model"].get(k, v)
                         for k, v in zip(PARAMETERS, baseline, strict=True)])
    best = mean = baseline
    scale = (high-low)*.22
    history = []
    with ProcessPoolExecutor(max_workers=jobs, initializer=initialize, initargs=(directory,),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        for step in range(rounds):
            samples = rng.normal(mean, scale, (population, len(mean))).clip(low, high)
            samples[:2] = baseline, best
            options = [dict(zip(PARAMETERS, row.tolist(), strict=True)) for row in samples]
            costs = evaluate(pool, osc, rows[::2], options, targets[::2])
            ranked = np.argsort(costs, kind="stable")
            keep = ranked[np.isfinite(costs[ranked])][:max(2, population//4)]
            if not len(keep):
                raise ValueError("No valid MIDI completions")
            best = samples[keep[0]].copy()
            mean = samples[keep].mean(0)
            scale = np.maximum(samples[keep].std(0), .04*(high-low))
            history.append(dict(round=step, baseline=float(costs[0]), best=float(costs[keep[0]]),
                                valid=int(np.isfinite(costs).sum()), params=options[keep[0]]))
            print(history[-1], flush=True)
        finalists = [dict(zip(PARAMETERS, x.tolist(), strict=True)) for x in (baseline, best)]
        test = evaluate(pool, osc, rows[1::2], finalists, targets[1::2])
        print("Separate inventory chapters", test, flush=True)
        if not np.isfinite(test).all():
            raise ValueError("Invalid MIDI on a separate chapter")
    report = dict(train=[r["id"] for r, _, _ in rows[::2]],
                  validation=[r["id"] for r, _, _ in rows[1::2]], history=history,
                  validation_loss=test.tolist(), params=finalists[-1])
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "bank", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--rounds", type=int, default=5)
    cli.add_argument("--population", type=int, default=12)
    args = cli.parse_args()
    if args.jobs < 1 or args.rounds < 1 or args.population < 4:
        cli.error("Expected positive job and round counts and population >= 4")
    run(args.corpus, args.bank, args.output, args.jobs, args.rounds, args.population)
