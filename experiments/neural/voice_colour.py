#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure spectral colour and optimize a residual through frozen neural synthesis."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK, load_network
from training.corpus.splits import VALID
from training.corpus.clause_batches import load, Batches
from inference.models.reading_colour import Colour
from inference.models.vocoder import Vocoder, slaney, SIZE, STEP


@torch.no_grad()
def prepare(work, state, stress=None, *, pitch=False):
    vocab, x, target, train, validation = load(
        work/"control-all", work/"clause-units.json", "cuda", VALID, work/"mel22", stress)
    if state["vocab"] != vocab or state.get("stress") or "accent" in state:
        raise ValueError("Expected Context acoustic features")
    # Aligned inputs contain no text-predicted half-word pitch offsets.
    if "prominence" in state:
        state = {k: v for k, v in state.items() if k != "prominence"}
    net = load_network(state).cuda()
    cache = torch.empty_like(target)
    if pitch:
        predicted = target.new_empty(len(target), 2)
        teacher = torch.zeros_like(predicted)
    groups = []
    for batches in (train, validation):
        groups.append({int(k): v for k, v in batches.groups.items()})
        for width, spans in groups[-1].items():
            clock = torch.arange(width, device="cuda")
            for batch in spans.split(max(1, 12288//width)):
                start, length = batch.unbind(1)
                valid = clock < length[:, None]
                ids = (start[:, None]+clock).masked_fill(~valid, 0)
                rows = x[ids, :-1].float().masked_fill(~valid[..., None], 0)
                mel, _, tone, voice, _ = net(rows, valid)
                if pitch:
                    index = ids[valid]
                    predicted[index] = torch.stack((tone, voice.sigmoid()), -1)[valid].half()
                    if batches is train:
                        hz = x[index, -1].float()
                        teacher[index] = torch.stack((5*(hz.clamp_min(1)/194).log(), hz > 0), -1).half()
                cache[ids[valid]] = mel[valid].half()
    if pitch:
        return cache, target, *groups, predicted, teacher
    if stress is not None:
        return cache, target, *groups, x[:, :-1]
    return cache, target, *groups


def aligned_reader(*, pitch=False):
    """Rebuild the common input from the selected sentence punctuation model."""
    from inference.frontend.lexical_stress import load as positions
    state = torch.load(WORK/"punctS/selected/attention.pt", map_location="cpu", weights_only=True)
    return state, prepare(WORK, state, positions(WORK/"hard20/stress.dict"), pitch=pitch)


def analyse(audio, window, bands):
    stft = torch.stft(audio.float(), SIZE, STEP, window=window, return_complex=True)
    return (stft.abs().transpose(1, 2)[:, :-1] @ bands).clamp_min(1e-5).log()


def broad_power(z, mask):
    """Log RMS by broad frequency region using only active speech."""
    # Pool energy before taking logs so an isolated peak cannot hide in a band.
    z = (2*z).masked_fill(~mask.bool()[:, :, None], -60).exp().sum(1)
    bands = z.split([12, 12, 16, 15, 15, 10], -1)
    level = .5*torch.stack([band.mean(1) for band in bands], 1).clamp_min(1e-20).log()
    return level-level.mean(1, keepdim=True)


def metrics(output, target, valid):
    # Ignore boundary padding and the quiet regions served by the pause model.
    mask = (valid & (target.amax(-1) > -4.5)).float()
    def mean(z):
        return (z*mask).sum(1)/mask.sum(1).clamp_min(1)
    def envelope(z):
        return torch.nn.functional.avg_pool1d(z, 7, 1, 3, count_include_pad=False)
    error = output-target
    # Subtract the utterance level offset, retaining changes in spectral tilt.
    shift = mean(error.mean(-1))
    centred = error-shift[:, None, None]
    profile = (centred*mask[:, :, None]).sum(1)/mask.sum(1, keepdim=True).clamp_min(1)
    # Log magnitude, smooth spectral envelope, and long-term energy by band.
    def power(z):
        return .5*((2*z).masked_fill(~mask.bool()[:, :, None], -60).logsumexp(1))
    balance = power(output)-power(target)
    balance = balance-balance.mean(1, keepdim=True)
    def ranked(z):
        return z.masked_fill(~mask.bool()[:, :, None], -100).sort(dim=1).values
    distribution = (ranked(output-shift[:, None, None])-ranked(target)).abs()
    distance = distribution.mean(2).sum(1)/mask.sum(1).clamp_min(1)
    broad = (broad_power(output, mask)-broad_power(target, mask)).abs().mean(1)
    return torch.stack([mean(centred.abs().mean(-1)), mean(envelope(centred).abs().mean(-1)),
                        profile.abs().mean(-1), balance.abs().mean(-1), shift.abs(), distance, broad], 1)


def batch(rows, target, ids):
    valid = ids >= 0
    x = rows[ids].float()
    lengths = valid.sum(1)
    # Extend the final frame through the padded suffix.
    x = torch.where(valid[..., None], x, x[torch.arange(len(x), device=x.device), lengths-1][:, None])
    clock = torch.arange(ids.size(1), device=x.device)
    return x, target[ids].float(), (clock >= 3) & (clock < lengths[:, None]-3)


def setup():
    return Vocoder("cuda"), torch.hann_window(SIZE, device="cuda"), slaney().cuda()


def decode(mel, decoder, window, bands, mixed):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed):
        audio = decoder.synthesize(mel)
    return analyse(audio, window, bands)


def sample_set(groups, budget=512):
    return Batches({k: v.cpu().tolist() for k, v in groups.items() if k <= budget}, "cuda")


@torch.no_grad()
def validate(net, data, engine, samples):
    values = []
    for ids in samples:
        x, target, valid = batch(*data[:2], ids)
        y = decode(net(x), *engine, False)
        values.append(metrics(y, target, valid))
    return torch.cat(values).mean(0)*8.68589


def train(state, data, engine, samples, folder, width, steps, seed, weight=0., wide=0., extend_penalty=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sampler = sample_set(data[2])
    net = Colour(width).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.002 if width else .04, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0001)
    folder.mkdir()
    best = float("inf")
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    for step in range(1, steps+1):
        ids = sampler.sample(384, rng)
        x, target, valid = batch(*data[:2], ids)
        mel = net(x)
        y = decode(mel, *engine, True)
        mag, env, profile, power, offset, distance, broad = metrics(y, target, valid).mean(0)
        delta = (mel-x).square()
        penalty = delta.mean() if extend_penalty else delta[ids >= 0].mean()
        loss = (wide*broad+weight*distance+mag+env+.5*profile+.35*power
                +.15*offset+.15*penalty)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        schedule.step()
        if step in (1, 10) or step%50 == 0 or step == steps:
            scores = validate(net, data, engine, samples)
            end.record()
            end.synchronize()
            print(width, seed, step, scores.cpu().numpy().round(3),
                  round(start.elapsed_time(end)/1000, 2), torch.cuda.max_memory_allocated()//2**20,
                  flush=True)
            value = float(scores[:4].sum()+weight*scores[5]+wide*scores[6])
            if value < best:
                best = value
                torch.save(dict(state, colour=net.state_dict(), colour_width=width,
                                colour_step=step, colour_seed=seed, colour_rank=weight, colour_broad=wide,
                                colour_extend=extend_penalty), folder/"attention.pt")


def validation_samples(data):
    samples = []
    for width, spans in sorted(data[3].items()):
        clock = torch.arange(width, device="cuda")
        for chunk in spans.split(max(1, 1536//width)):
            start, length = chunk.unbind(1)
            samples.append(torch.where(clock < length[:, None], start[:, None]+clock, -1))
    return samples


def assess(data, engine, folders):
    samples = validation_samples(data)
    print("validation", sum(len(batch) for batch in samples), flush=True)
    for folder in [None, *folders]:
        if folder is None:
            name, step, net = "base", 0, Colour()
        else:
            state = torch.load(folder/"attention.pt", weights_only=True, map_location="cpu")
            name, step = folder.name, state["colour_step"]
            net = Colour(state["colour_width"])
            net.load_state_dict(state["colour"])
        score = validate(net.cuda(), data, engine, samples)
        print(name, step, score.cpu().numpy().round(4), flush=True)


def run(state, data, root, seeds, steps, variants, extend_penalty):
    engine = setup()
    torch.manual_seed(331)
    rng = np.random.default_rng(331)
    sampler = sample_set(data[3])
    samples = [sampler.sample(512, rng) for _ in range(6)]
    print("base", validate(Colour().cuda(), data, engine, samples), flush=True)
    folders = []
    for seed in seeds:
        for name, width, weight, wide in (("bias", 0, 0., 0.), ("frame", 64, 0., 0.),
                                         ("rank", 64, 1.5, 0.), ("broad", 64, 1.5, 1.5)):
            if name not in variants or (name == "bias" and seed != seeds[0]):
                continue
            folders.append(root/f"{name}{seed}")
            print(name, seed, flush=True)
            train(state, data, engine, samples, folders[-1], width, steps, seed, weight, wide, extend_penalty)
    assess(data, engine, folders)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=[331, 332])
    cli.add_argument("--steps", type=int, default=250)
    variants = ("bias", "frame", "rank", "broad")
    cli.add_argument("--variants", nargs="+", choices=variants, default=variants)
    cli.add_argument("--extend-penalty", action="store_true",
                     help="Repeat the initial screen with the correction penalty on replicated tails")
    args = cli.parse_args()
    if args.steps < 1:
        cli.error("Expected positive training steps")
    torch.set_num_threads(1)
    state = torch.load(WORK/"context/attention.pt", map_location="cpu", weights_only=True)
    args.output.mkdir()
    run(state, prepare(WORK, state), args.output, args.seeds, args.steps, args.variants, args.extend_penalty)
