#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit Vocos's waveform projection to Cori with and without harmonic supervision."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.inflection_ceiling import track
from experiments.neural.retime_freeze import panel, split, WORK
from experiments.neural.vocoder_reconstruction import load
from experiments.neural.vocoder_resolution import hnr
from inference.cli import load_network
from inference.frontend.clauses import word_features
from inference.models.control_frames import context as phone_context, expand
from inference.models.vocoder import RATE, SIZE, STEP, slaney
from inference.models.vocos_decoder import VocosDecoder, move_centres

BANDS = (125, 750, 1600, 3500, 7500)
SEEDS = (853, 854)


def amplitude(audio, window):
    pad = (SIZE-STEP)//2
    frames = F.pad(audio, (pad, pad), mode="reflect").unfold(-1, SIZE, STEP)
    return torch.fft.rfft(frames*window).abs()


def harmonicity(magnitude, mask, edges):
    power = magnitude.square()
    harmonic = power*mask
    partition = torch.stack([torch.stack((harmonic[..., a:b].sum(-1), power[..., a:b].sum(-1)), -1)
                             for a, b in zip(edges[:-1], edges[1:], strict=True)], -2)
    periodic, total = partition.unbind(-1)
    ratio = (periodic+1e-5).log()-(total-periodic+1e-5).clamp_min(1e-5).log()
    return ratio, total


def average(x, mask):
    return (x*mask).sum()/mask.sum().clamp_min(1)


@torch.no_grad()
def aligned_controls(vocab, name, parts, mel):
    """Recover inventory inputs and measured controls on the original sample clock."""
    start, first, last = parts[0][0], parts[0][2], parts[-1][3]
    frames = (start+np.arange(len(mel))*STEP*100/RATE).astype(int)
    with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as ref:
        labels, onsets = ref["labels"], ref["onset"]
        phones = phone_context(labels, onsets, vocab)
        features = []
        for _, _, i, j, words, mark, prev in parts:
            ids = onsets[i:j].cumsum()-1
            if ids[0] != 0 or ids[-1]+1 != len(words):
                raise ValueError(f"Mismatched aligned words in {name}")
            features.append(np.column_stack((phones[i:j], word_features(words, mark, prev)[ids])))
        frame_phones = ref["idx"][frames]-first
        if frame_phones[0] < 0 or frame_phones[-1] >= last-first:
            raise ValueError(f"Acoustic frames outside the aligned passage in {name}")
        counts = np.bincount(frame_phones, minlength=last-first)
        pitch = torch.from_numpy(ref["f0"][frames]).to(mel.device)
    x = torch.from_numpy(expand(np.concatenate(features), counts)).to(mel.device)[None]
    if x.shape[1] != len(mel):
        raise ValueError(f"Mismatched acoustic clock in {name}")
    voiced = pitch > 0
    tone = (pitch.clamp_min(1)/194).log()*5*voiced
    power = (mel.logsumexp(-1)-1)/2
    teacher = torch.stack((tone, voiced, power), -1)[None]
    valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
    return x, valid, teacher


@torch.no_grad()
def aligned_mel(reader, vocab, name, parts, mel):
    x, valid, teacher = aligned_controls(vocab, name, parts, mel)
    return reader(x, valid, teacher, force_teacher=True)[0]


def inventory_passages():
    base = []
    for key, name, part, _, _ in panel():
        frames = (part[-1][1]-part[0][0])*RATE/(100*STEP)
        if 90 <= frames <= 650:
            base.append((key, name, part))
    for (key, name, parts), (loaded, wave, m) in zip(base, load(base), strict=True):
        if loaded != key:
            raise ValueError("Mismatched inventory order")
        yield key, name, parts, wave, m


def harmonic_targets(wave, mel_frames, targets, hz, edges):
    timepoints = (np.arange(mel_frames)+.5)*STEP/RATE
    y = wave.cpu().numpy()
    f0 = track(y, RATE, timepoints, 485)
    reliable = (f0 > 0) & (hnr(y, timepoints) >= 10.)
    pitch = torch.as_tensor(f0, device=wave.device, dtype=torch.float32).clamp_min(85.)
    harmonic_bin = (hz/pitch[:, None]).round().clamp_min(1.)
    distance = (hz-harmonic_bin*pitch[:, None]).abs()
    width = (.19*pitch[:, None]).clamp(18., 32.)
    mask = (-(distance/width).square()*.5).exp()
    harmonic, power = harmonicity(targets, mask, edges)
    # Weight only voiced bands with usable power, relative to the same frame.
    weight = power/(.02*power.sum(-1, keepdim=True)+1e-5)
    weight = weight.clamp(max=1)*torch.as_tensor(reliable[:, None], device=wave.device)
    return mask, harmonic, weight


@torch.no_grad()
def prepare(model, window, bank, hz, edges, reader=None, vocab=None):
    groups = [[], []]
    for key, name, parts, wave, m in inventory_passages():
        targets = amplitude(wave[None], window)[0]
        logmel = (targets @ bank).clamp_min(1e-5).log()
        x = move_centres(m[None])
        recorded = x.transpose(1, 2)
        if reader is None:
            alternate = F.avg_pool1d(recorded, 3, stride=1, padding=1, count_include_pad=False)
        else:
            alternate = move_centres(aligned_mel(reader, vocab, name, parts, m)).transpose(1, 2)
        hidden = torch.cat([model.backbone(recorded), model.backbone(alternate)])
        mask, harmonic, weight = harmonic_targets(wave, len(m), targets, hz, edges)
        groups[split(name)].append((hidden.half(), logmel, targets.clamp_min(.015).log(), mask.half(),
                                    harmonic, weight))
    return groups


def batch(rows, variant):
    hidden, logmel, target, mask, harmonic, weight = zip(*rows, strict=True)
    length = torch.tensor([len(x) for x in logmel], device=logmel[0].device)
    out = tuple(pad_sequence(x, batch_first=True) for x in (
        [v[variant] for v in hidden], logmel, target, mask, harmonic, weight))
    timepoints = torch.arange(out[0].shape[1], device=length.device)
    return *out, (timepoints >= 4) & (timepoints < length[:, None]-4)


def rendered_magnitude(head, features, window):
    from minimal_vocoders.vocos import istft_same

    mag, phase = head(features.float()).transpose(1, 2).chunk(2, dim=1)
    audio = istft_same(torch.polar(mag.clamp(max=np.log(100.)).exp(), phase), SIZE, STEP, window)
    return amplitude(audio, window)


def broad_spectrum(mel):
    bands = mel.unflatten(-1, (8, 10)).sum(-1).clamp_min(1e-5).log()
    return bands-bands.mean(-1, keepdim=True)


def errors(head, pack, context, anchor=None):
    window, bank, edges = context
    h, logmel, target, mask, harmonic, weight, valid = pack
    mag = rendered_magnitude(head, h, window)
    bands = mag @ bank
    delta = bands.clamp_min(1e-5).log()-logmel
    active = valid & (logmel.amax(-1) > -4.5)
    level = (delta.mean(-1)*active).sum(-1)/active.sum(-1).clamp_min(1)
    mel = average((delta-level[:, None, None]).abs().mean(-1), active)
    logmag = mag[..., :edges[-1]].clamp_min(.015).log()
    spectrum = average((logmag-target[..., :edges[-1]]-level[:, None, None]).abs().mean(-1), active)
    balance, _ = harmonicity(mag, mask, edges)
    periodic = average((balance-harmonic).abs(), weight*active[..., None])
    values = [mel, spectrum, periodic, level.abs().mean()]
    if anchor is not None:
        with torch.no_grad():
            reference = broad_spectrum(rendered_magnitude(anchor, h, window) @ bank)
        values.append(average((broad_spectrum(bands)-reference).abs().mean(-1), active))
    return torch.stack(values)


@torch.no_grad()
def validate(head, groups, context, anchor=None):
    return torch.stack([torch.stack([errors(head, p, context, anchor) for p in group]).mean(0)
                        for group in groups])


def run(args):
    decoder = VocosDecoder("cuda").network.requires_grad_(False)
    window = torch.hann_window(SIZE, device="cuda")
    bank = slaney().cuda()
    hz = torch.fft.rfftfreq(SIZE, 1/RATE, device="cuda")
    edges = np.searchsorted(hz.cpu().numpy(), BANDS).tolist()
    context = (window, bank, edges)
    parent = torch.load(args.parent, map_location="cpu", weights_only=True)
    if parent.get("generator") or parent.get("vocos_projection"):
        raise ValueError("Expected an unadapted waveform decoder in the parent checkpoint")
    reader = None
    if args.reader_inputs:
        reader = load_network(parent).cuda().eval()
        # The aligned phone features have no text-inferred prominence channel.
        if hasattr(reader, "prominence"):
            del reader.prominence
    train, inner = prepare(decoder, window, bank, hz, edges, reader, parent["vocab"])
    del reader
    variants = ("recorded", "reader") if args.reader_inputs else ("recorded",)
    report = {"validation_inputs": variants, "passages": [len(train), len(inner)],
              "seconds": [sum(len(row[1]) for row in s)*STEP/RATE for s in (train, inner)], "curves": {}}
    print({k: v for k, v in report.items() if k != "curves"}, flush=True)
    dev = [[batch(inner[j:j+4], i) for j in range(0, len(inner), 4)]
           for i in range(len(variants))]
    tune = decoder.out
    original = {k: v.detach().clone() for k, v in tune.state_dict().items()}
    report["base"] = validate(tune, dev, context).squeeze(0).tolist()
    coefficients = sum(p.numel() for p in tune.parameters())
    print("base", report["base"], "projection coefficients", coefficients, flush=True)
    args.output.mkdir()
    anchor = deepcopy(tune) if args.anchor_spectrum else None
    tune.requires_grad_(True)
    bins = SIZE//2+1
    if (args.split_projection or args.anchor_spectrum) and tune.out_features != 2*bins:
        raise ValueError("Expected consecutive magnitude and phase outputs")
    if args.anchor_spectrum:
        runs = [(f"anchor-{w:g}", .35, slice(bins, None), w) for w in args.anchor_spectrum]
    elif args.split_projection:
        runs = (("magnitude", .35, slice(bins, None), 0.), ("phase", .35, slice(0, bins), 0.))
    elif args.reader_inputs:
        runs = (("recorded", .35, None, 0.), ("reader", .35, None, 0.))
    else:
        runs = (("spectral", 0., None, 0.), ("harmonic", .35, None, 0.))
    parameters = tuple(tune.parameters())
    for mode, weight, frozen_rows, anchor_weight in runs:
        for seed in args.seeds:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            tune.load_state_dict(original)
            # Frozen rows get zero gradients, zero optimizer history and no weight decay.
            opt = torch.optim.AdamW(parameters, lr=.00005, fused=True, weight_decay=0.)
            name = f"{mode}-{seed}"
            curve = report["curves"][name] = {}
            selected = None
            best = float("inf")
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            for step in range(1, args.steps+1):
                rows = [train[j] for j in rng.integers(len(train), size=3)]
                if args.reader_inputs:
                    variant = int(mode != "recorded" and step%3 != 0)
                else:
                    variant = int(step%3 == 0)
                reference = anchor if variant else None
                values = errors(tune, batch(rows, variant), context, reference)
                mel, spectrum, periodic, level = values[:4]
                loss = mel+.35*spectrum+weight*periodic+.15*level
                if reference is not None:
                    loss = loss+anchor_weight*values[-1]
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if frozen_rows is not None:
                    for parameter in parameters:
                        parameter.grad[frozen_rows].zero_()
                torch.nn.utils.clip_grad_norm_(parameters, 1.)
                opt.step()
                if step in (25, 100, 200, 400, 800, args.steps):
                    val = validate(tune, dev, context, anchor)
                    metric = float(val[:, :4].mean(0) @ val.new_tensor([1., .35, .20, .15]))
                    if not np.isfinite(metric):
                        raise ValueError("Nonfinite selection score")
                    curve[step] = val.squeeze(0).tolist()
                    print(name, step, curve[step], flush=True)
                    if metric < best:
                        best = metric
                        selected = {k: v.detach().cpu().clone() for k, v in tune.state_dict().items()}
                        curve["selected"] = step
            curve["seconds"] = time.monotonic()-start
            curve["peak_mib"] = torch.cuda.max_memory_allocated()/2**20
            curve["trainable"] = coefficients if frozen_rows is None else coefficients//2
            if anchor is not None:
                curve["anchor_weight"] = anchor_weight
            if frozen_rows is not None and any(
                    not torch.equal(tensor[frozen_rows], original[k][frozen_rows].cpu())
                    for k, tensor in selected.items()):
                raise ValueError(f"Frozen projection rows changed in {name}")
            dest = args.output/name
            dest.mkdir()
            torch.save(dict(parent, vocoder="vocos", vocos_projection=selected), dest/"attention.pt")
    (args.output/"training.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parent", type=Path, default=WORK/"inverted/attention.pt")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--reader-inputs", action="store_true",
                        help="Compare recorded conditioning with a mix of recorded and model-predicted mels")
    fitting = parser.add_mutually_exclusive_group()
    fitting.add_argument("--split-projection", action="store_true",
                         help="Fit separate magnitude-only and phase-only heads with mixed conditioning")
    fitting.add_argument("--anchor-spectrum", type=float, nargs="+", metavar="WEIGHT",
                         help="Fit magnitudes while regularizing broad spectral changes from the parent")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Steps must be positive")
    if (args.split_projection or args.anchor_spectrum) and not args.reader_inputs:
        parser.error("Projection-specific fitting requires --reader-inputs")
    if args.anchor_spectrum and (any(not math.isfinite(w) or w <= 0 for w in args.anchor_spectrum)
                                 or len({f"{w:g}" for w in args.anchor_spectrum}) != len(args.anchor_spectrum)):
        parser.error("Spectral anchor weights must be finite, positive and distinct")
    torch.set_num_threads(1)
    run(args)
