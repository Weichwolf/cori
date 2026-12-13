#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Continue the acoustic decoder on text-predicted phone clocks."""

import argparse
from itertools import chain
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.retime_data import WORK, load_network, matches, panel, reference, split
from experiments.neural.spectral_clock import average, centred, digest, envelope
from inference.models.vocoder import spectrum
from inference.models.vocos_decoder import VocosDecoder, move_centres

PARENT = WORK/"neural/neural.pt"
STEPS = (40, 120, 240, 480)
SEEDS = (873, 874)
SELECT = (1., .35, .20, .18)


def align_targets(frames, labels, onset, actual, mel, idx, silence):
    """Interpolate spectra by phone phase and mark uninterrupted matched joins."""
    starts = np.flatnonzero(frames[:, -1] < -1+2/(7*np.exp(frames[:, -2])))
    ends = np.r_[starts[1:], len(frames)]
    cuts = np.searchsorted(idx, np.arange(idx.max()+2))
    matched = list(matches(frames[starts], actual, onset, labels, silence))
    targets = np.zeros((len(frames), 80), dtype=np.float32)
    active = np.zeros(len(frames), dtype=bool)
    joins = active.copy()
    previous = (-2, -2)
    for a, b in matched:
        if b+1 >= len(cuts) or cuts[b] == cuts[b+1]:
            continue
        start, end = starts[a], ends[a]
        left, right = cuts[b:b+2]
        position = (left-.5+(np.arange(end-start)+.5)*(right-left)/(end-start)).clip(left, right-1)
        lo = position.astype(int)
        delta = (position-lo)[:, None]
        target = mel[lo]+delta*(mel[(lo+1).clip(max=right-1)]-mel[lo])
        targets[start:end] = target
        active[start:end] = target.max(-1) > -5.5
        if previous == (a-1, b-1):
            joins[start-2:start+2] = True
        previous = (a, b)
    return targets, active, joins


@torch.inference_mode()
def prepare(source, output):
    if digest(PARENT) != digest(WORK/"inverted/attention.pt"):
        raise ValueError("Freeze and fitting checkpoints differ")
    state = torch.load(PARENT, weights_only=True, map_location="cpu")
    model = load_network(state).cuda().eval()
    vocabulary = state["vocab"]
    groups = list(panel())
    pending = {}
    for shard in range(3):
        for key, name, parts, frames in torch.load(source/f"x{shard}.pt", weights_only=True, map_location="cpu"):
            if key in pending:
                raise ValueError(f"Duplicate frozen sentence {key}")
            pending[key] = (name, parts, frames)
    if set(pending) != {r[0] for r in groups}:
        raise ValueError("Frozen passages differ from the inventory ledger")
    captured = []
    hook = model.back[0].register_forward_pre_hook(lambda _block, inputs: captured.append(inputs[0]))
    cache = []
    for key, name, parts, _, _ in groups:
        frozen_name, frozen_parts, frames = pending.pop(key)
        if (frozen_name, frozen_parts) != (name, parts):
            raise ValueError(f"Frozen metadata differs for {key}")
        labels, onset, actual, natural, idx, _ = reference(name, parts, vocabulary)
        target, active, joins = align_targets(frames.numpy(), labels, onset, actual, natural, idx, vocabulary["#"])
        frames = frames[None].cuda()
        valid = torch.ones(frames.shape[:2], device=frames.device, dtype=torch.bool)
        base = model(frames, valid)[0][0]
        cache.append((key, name, captured.pop()[0].cpu(), base.cpu(), torch.from_numpy(target).half(),
                      torch.from_numpy(active), torch.from_numpy(joins)))
    hook.remove()
    torch.save(dict(parent=digest(PARENT), rows=cache), output)
    for fold in (0, 1):
        rows = [r for r in cache if split(r[1]) == fold]
        print(fold, "passages", len(rows), "speech frames", sum(int(r[-2].sum()) for r in rows),
              "join frames", sum(int((r[-2] & r[-1]).sum()) for r in rows), flush=True)


def pack(rows):
    hidden, base, target, active, joins = (pad_sequence(x, batch_first=True) for x in zip(*rows, strict=True))
    lengths = [len(r[0]) for r in rows]
    valid = torch.arange(hidden.shape[1], device=hidden.device)[None] < hidden.new_tensor(lengths)[:, None]
    return hidden, base, target.float(), active, joins, valid, lengths


def decoder_output(model, hidden, valid):
    for block in model.back:
        hidden = block(hidden, valid[..., None])
    return model.mel(hidden).float()*2-6


def errors(output, target, active, joins):
    delta = output-target
    raw = average(delta.abs().mean(-1), active)
    shape = average(envelope(centred(delta)).abs().mean(-1), active)
    # Use the same interval on both clocks after mapping reference phone phase.
    motion = envelope(delta[:, 2:]-delta[:, :-2]).abs().mean(-1)
    seam = average(motion, joins[:, 1:-1] & active[:, :-2] & active[:, 2:])
    return torch.stack((raw, shape, seam))


@torch.no_grad()
def evaluate(model, packs):
    scores = []
    for h, base, target, active, joins, valid, _ in packs:
        output = decoder_output(model, h, valid) if model else base
        departure = average((output-base).abs().mean(-1), valid)
        scores.append(torch.cat((errors(output, target, active, joins), departure[None])))
    return torch.stack(scores).mean(0)


def train_arm(state, fitting, inner, wave, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = load_network(state).cuda().eval().requires_grad_(False)
    model.mel.requires_grad_(True)
    if mode != "head":
        model.back.requires_grad_(True)
    params = [p for p in chain(model.back.parameters(), model.mel.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=5e-5, fused=True)
    marks = {}
    choice = None
    best = float("inf")
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, STEPS[-1]+1):
        batch = [fitting[i] for i in rng.integers(len(fitting), size=4)]
        hidden, base, target, active, joins, valid, lengths = pack(batch)
        out = decoder_output(model, hidden, valid)
        raw, shape, seam = errors(out, target, active, joins)
        difference = (out-base).square().mean(-1)
        hold = .26*average(difference, valid)+.8*average(difference, valid & ~active)
        loss = raw+.30*shape+hold
        if mode == "join":
            loss = loss+.45*seam
            if step%4 == 0:
                length = lengths[0]
                waveform = wave(move_centres(out[:1, :length]).transpose(1, 2))
                decoded = spectrum(waveform)[:, :length]
                mask = active[:1, :length].clone()
                mask[:, :4] = mask[:, -4:] = False
                actual_error = errors(decoded, target[:1, :length], mask, joins[:1, :length])
                loss = loss+.25*(actual_error @ actual_error.new_tensor([.6, .3, .5]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        if step in STEPS:
            score = evaluate(model, inner)
            metric = float(score @ score.new_tensor(SELECT))
            if not np.isfinite(metric):
                raise ValueError("Nonfinite selection error")
            marks[step] = score.tolist()
            print(mode, seed, step, marks[step], flush=True)
            if metric < best:
                best = metric
                trained = dict(model.named_parameters())
                weights = {k: trained[k].detach().cpu().clone() for k in state["net"]
                           if k in trained and trained[k].requires_grad}
                choice = dict(step=step, weights=weights)
    report = dict(curve=marks, step=choice["step"], parameters=sum(x.numel() for x in params),
                  seconds=time.monotonic()-start, peak_mib=torch.cuda.max_memory_allocated()//2**20)
    return choice, report


def fit(source, output):
    cache = torch.load(source, weights_only=True, map_location="cpu")
    if cache["parent"] != digest(PARENT):
        raise ValueError("Cache belongs to a different reader")
    groups = [[], []]
    for _, name, *row in cache["rows"]:
        groups[split(name)].append(tuple(x.cuda() for x in row))
    fitting, inner = groups
    packs = [pack(inner[i:i+4]) for i in range(0, len(inner), 4)]
    state = torch.load(PARENT, weights_only=True, map_location="cpu")
    wave = VocosDecoder("cuda").network.requires_grad_(False)
    report = dict(parent=evaluate(None, packs).tolist(), fits={})
    print("parent", report["parent"], flush=True)
    output.mkdir()
    for mode in ("head", "back", "join"):
        for seed in SEEDS:
            choice, result = train_arm(state, fitting, packs, wave, mode, seed)
            label = f"{mode}-{seed}"
            torch.save(dict(parent=cache["parent"], **choice), output/(label+".pt"))
            report["fits"][label] = result
            print(label, "selected", result["step"], round(result["seconds"], 2), result["peak_mib"], flush=True)
    (output/"training.json").write_text(json.dumps(report, indent=2)+"\n")


def select(fitting, output, pitch):
    trial = json.loads((fitting/"training.json").read_bytes())["fits"]
    parent = torch.load(PARENT, weights_only=True, map_location="cpu")
    reader = torch.load(pitch, weights_only=True, map_location="cpu")
    if ("word_accents" not in reader or reader["vocab"] != parent["vocab"] or
            reader["net"].keys() != parent["net"].keys() or
            not all(torch.equal(t, reader["net"][k]) for k, t in parent["net"].items())):
        raise ValueError("Expected a pitch variant of the fitting checkpoint")
    output.mkdir()
    picked = {}
    for mode in ("head", "back", "join"):
        scores = {k: np.dot(v["curve"][str(v["step"])], SELECT)
                  for k, v in trial.items() if k.startswith(mode+"-")}
        key = min(scores, key=scores.get)
        choice = torch.load(fitting/(key+".pt"), weights_only=True, map_location="cpu")
        if choice["parent"] != digest(PARENT):
            raise ValueError("Selected continuation belongs to a different reader")
        target = output/mode
        target.mkdir()
        torch.save(dict(reader, net={**reader["net"], **choice["weights"]}), target/"attention.pt")
        picked[mode] = key
    (output/"selection.json").write_text(json.dumps(picked, indent=2)+"\n")
    print(picked, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("prepare", "fit", "select"))
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--pitch", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.mode == "prepare":
        prepare(args.input, args.output)
    elif args.mode == "fit":
        fit(args.input, args.output)
    else:
        if args.pitch is None:
            cli.error("select requires the pitch checkpoint")
        select(args.input, args.output, args.pitch)
