#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare local spectral alignment and waveform supervision on one text clock."""

import argparse
from hashlib import file_digest
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.retime_data import WORK, load_network, matches, panel, ranks, reference, split
from inference.models.reading_codec import Acoustic
from inference.models.vocos_decoder import VocosDecoder, move_centres
from inference.models.vocoder import spectrum

OFFSETS = np.arange(-2, 3)
LIMIT = .7


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def prepare(root):
    checkpoint = WORK/"inverted/attention.pt"
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    net = load_network(state).cuda().eval()
    vocab = state["vocab"]
    cache = {}
    for i in range(3):
        for key, name, group, x in torch.load(root/f"x{i}.pt", weights_only=True, map_location="cpu"):
            if key in cache:
                raise ValueError("Duplicate frozen passage")
            cache[key] = name, group, x
    if set(cache) != {entry[0] for entry in panel()}:
        raise ValueError("Incomplete frozen inventory panel")
    hidden = []
    hook = net.mel[0].register_forward_hook(lambda _module, _inputs, out: hidden.append(out))
    rows = []
    for key, name, group, _, _ in panel():
        frozen_name, frozen_group, x = cache.pop(key)
        if (frozen_name, frozen_group) != (name, group):
            raise ValueError("Frozen passage metadata differ")
        # Reuse the exact-pronunciation guard from the text-clock study.
        labels, onset, actual, mel, idx, _ = reference(name, group, vocab)
        data = x.numpy()
        starts = np.flatnonzero(data[:, -1] < -1+2/(7*np.exp(data[:, -2])))
        ends = np.r_[starts[1:], len(data)]
        mel_cuts = np.searchsorted(idx, np.arange(idx.max()+2))
        word_clock = np.cumsum((data[:, 7] == 1) & np.isin(np.arange(len(data)), starts))-1
        target = np.zeros((len(x), len(OFFSETS), 80), dtype=np.float16)
        eligible = np.zeros(len(x), dtype=bool)
        for a, b in matches(data[starts], actual, onset, labels, vocab["#"]):
            if b+1 >= len(mel_cuts) or mel_cuts[b] == mel_cuts[b+1]:
                continue
            left, right = mel_cuts[b:b+2]
            stage = ranks(ends[a]-starts[a], right-left)+left
            indices = (stage[:, None]+OFFSETS).clip(left, right-1)
            target[starts[a]:ends[a]] = mel[indices]
            eligible[starts[a]:ends[a]] = mel[stage].max(-1) > -5.5
        frames = x[None].cuda()
        mel = net(frames, torch.ones(frames.shape[:2], device="cuda", dtype=torch.bool))[0]
        rows.append((key, name, hidden.pop()[0].half().cpu(), mel[0].half().cpu(),
                     torch.from_numpy(target), torch.from_numpy(eligible),
                     torch.from_numpy(word_clock)))
        if len(rows)%100 == 0:
            print("prepared passages", len(rows), flush=True)
    hook.remove()
    torch.save(dict(rows=rows, parent=digest(checkpoint)), root/"spectral.pt")
    for i in (0, 1):
        selected = [r for r in rows if split(r[1]) == i]
        print("split", i, "passages", len(selected), "eligible frames", sum(int(r[-2].sum()) for r in selected),
              flush=True)


def batch(rows):
    h, mel, targets, keep, words = (pad_sequence(a, batch_first=True) for a in zip(*rows))
    lengths = torch.tensor([len(row[0]) for row in rows], device=h.device)
    padding = torch.arange(h.shape[1], device=h.device)[None] < lengths[:, None]
    return h.float(), mel.float(), targets.float(), keep, words, padding, lengths


def average(value, eligible):
    return (value*eligible).sum()/eligible.sum().clamp_min(1.)


def centred(x):
    return x-x.mean(-1, keepdim=True)


def envelope(x):
    shape = x.shape
    filtered = F.avg_pool1d(x.reshape(-1, 1, shape[-1]), 9, stride=1, padding=4, count_include_pad=False)
    return filtered.reshape(shape)


def profile(output, target, keep, words, word_count):
    """Pool only matched speech, aligned by word identity rather than frame time."""
    err = envelope(centred(output-target))*keep[..., None]
    index = words.clamp_min(0)[..., None].expand_as(err)
    sums = err.new_zeros(err.shape[0], word_count, err.shape[-1]).scatter_add_(1, index, err)
    counts = err.new_zeros(err.shape[0], word_count).scatter_add_(1, words.clamp_min(0), keep.float())
    return average((sums/counts.clamp_min(1.)[..., None]).abs().mean(-1), counts >= 3)


def shape_loss(output, candidates, nominal, keep, words, word_count):
    err = output[:, :, None]-candidates
    shape = envelope(centred(err)).abs().mean(-1)
    # Prefer the original matched phase when nearby samples have similar spectra.
    distance = output.new_tensor(OFFSETS.tolist()).square()*.025
    mix = (-(shape+distance)/.10).detach().softmax(-1)
    local = average((shape*mix).sum(-1), keep)
    energy = average((output-nominal).mean(-1).abs(), keep)
    exact = average((output-nominal).abs().mean(-1), keep)
    return .65*local+.35*exact+.2*energy+.25*profile(output, nominal, keep, words, word_count)


def assess(model, validation):
    results = []
    with torch.no_grad():
        for h, mel, target, keep, words, valid, _ in validation:
            out = model(h, mel, valid) if model else mel
            err = out-target[:, :, 2]
            results.append(torch.stack((average(err.abs().mean(-1), keep),
                                        average(envelope(centred(err)).abs().mean(-1), keep),
                                        average((out-mel).abs().mean(-1), valid))))
    return torch.stack(results).mean(0)


def fit_arm(train, validation, wave, mode, seed, steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Acoustic(train[0][0].shape[-1], "direct", 96, limit=LIMIT).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0006, fused=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    selected = None
    best = float("inf")
    checkpoints = {25, 80, 160, steps}
    for step in range(1, steps+1):
        model.train()
        rows = [train[i] for i in rng.integers(len(train), size=4)]
        h, mel, target, keep, words, valid, lengths = batch(rows)
        out = model(h, mel, valid)
        nominal = target[:, :, 2]
        err = out-nominal
        word_count = max(int(row[-1].max()) for row in rows)+1
        if mode == "point":
            pair = keep[:, 1:] & keep[:, :-1]
            loss = average(err.abs().mean(-1), keep)+.1*average(err.diff(dim=1).abs().mean(-1), pair)
        else:
            loss = shape_loss(out, target, nominal, keep, words, word_count)
        loss += .45*average((out-mel).square().mean(-1), valid)
        if mode == "wave" and step%4 == 0:
            n = int(lengths[0])
            audio = wave(move_centres(out[:1, :n]).transpose(1, 2))
            decoded = spectrum(audio)[:, :n]
            inner = keep[:1, :n].clone()
            inner[:, :3] = inner[:, -3:] = False
            loss += .4*shape_loss(decoded, target[:1, :n], nominal[:1, :n], inner, words[:1, :n], word_count)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step in checkpoints:
            metrics = assess(model.eval(), validation)
            print(mode, seed, step, metrics.tolist(), flush=True)
            score = float(metrics @ metrics.new_tensor([.55, .45, .04]))
            if not np.isfinite(score):
                raise ValueError("Nonfinite selection error")
            if score < best:
                best = score
                selected = dict(mode="direct", width=96, limit=LIMIT, seed=seed, step=step,
                                weights={k: v.cpu().clone() for k, v in model.state_dict().items()})
    print("selected", mode, seed, selected["step"], round(time.monotonic()-start, 2),
          torch.cuda.max_memory_allocated()//2**20, flush=True)
    return selected


def fit(args):
    checkpoint = WORK/"inverted/attention.pt"
    cache = torch.load(args.root/"spectral.pt", weights_only=True, map_location="cpu")
    if cache["parent"] != digest(checkpoint):
        raise ValueError("Cached controls use a different acoustic model")
    train, validation = [], []
    for _, name, *data in cache["rows"]:
        (train, validation)[split(name)].append(tuple(v.cuda() for v in data))
    batches = [batch(validation[j:j+4]) for j in range(0, len(validation), 4)]
    print("parent", assess(None, batches).tolist(), flush=True)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    wave = VocosDecoder("cuda").network.requires_grad_(False)
    for seed in args.seeds:
        for mode in args.modes:
            result = fit_arm(train, batches, wave, mode, seed, args.steps)
            directory = args.root/"fit"/str(seed)/mode
            directory.mkdir(parents=True)
            torch.save(dict(state, acoustic=result), directory/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("root", type=Path)
    train = sub.add_parser("fit")
    train.add_argument("root", type=Path)
    train.add_argument("--steps", type=int, default=240)
    train.add_argument("--seeds", type=int, nargs="+", default=[841, 842])
    modes = ("point", "shape", "wave")
    train.add_argument("--modes", nargs="+", choices=modes, default=modes)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.action == "prepare":
        prepare(args.root)
    elif args.steps > 0:
        fit(args)
    else:
        cli.error("--steps must be positive")
