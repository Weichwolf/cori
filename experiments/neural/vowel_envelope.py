#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Test frequency-domain spectral transport on matched vowels and the text clock."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.retime_data import WORK, load_network, matches, panel, ranks, reference, split
from experiments.neural.spectral_clock import OFFSETS, average, batch, centred, digest, envelope
from inference.frontend.text import VOWELS
from inference.models.reading_codec import Acoustic
from inference.models.vocoder import spectrum
from inference.models.vocos_decoder import VocosDecoder, move_centres

BASE = WORK/"neural/neural.pt"
SEEDS = (863, 864)
SELECTION_WEIGHTS = (1., .15, .10, .15)
LIMIT = .85
STEPS = (40, 120, 250, 500)
# Slaney mel band indices near 150, 745, 1660 and 2630 Hz.
BANDS = (3, 19, 39, 51)


@torch.inference_mode()
def prepare(source, output):
    state = torch.load(BASE, weights_only=True, map_location="cpu")
    net = load_network(state).cuda().eval()
    vocab = state["vocab"]
    hidden = []
    capture = net.mel[0].register_forward_hook(lambda _module, _args, out: hidden.append(out))
    files = (torch.load(source/f"x{i}.pt", weights_only=True, map_location="cpu") for i in range(3))
    rows = {}
    for entries in files:
        for key, name, group, x in entries:
            if key in rows:
                raise ValueError("Duplicate cached reading")
            rows[key] = name, group, x
    if set(rows) != {r[0] for r in panel()} or digest(BASE) != digest(WORK/"inverted/attention.pt"):
        raise ValueError("Unexpected parent or inventory ledger")
    cache = []
    for key, name, group, _, _ in panel():
        stored_name, stored_group, x = rows.pop(key)
        if (stored_name, stored_group) != (name, group):
            raise ValueError("Inconsistent frozen cache metadata")
        labels, onset, actual, mel, idx, voice = reference(name, group, vocab)
        data = x.numpy()
        starts = np.flatnonzero(data[:, -1] < -1+2/(7*np.exp(data[:, -2])))
        ends = np.r_[starts[1:], len(data)]
        cuts = np.searchsorted(idx, np.arange(idx.max()+2))
        targets = np.zeros((len(x), len(OFFSETS), 80), dtype=np.float16)
        eligible = np.zeros(len(x), dtype=bool)
        word_clock = np.cumsum((data[:, 7] == 1) & np.isin(np.arange(len(data)), starts))-1
        for predicted, recorded in matches(data[starts], actual, onset, labels, vocab["#"]):
            label = labels[recorded]
            if not label or label[0] not in VOWELS or recorded+1 >= len(cuts):
                continue
            left, right = cuts[recorded:recorded+2]
            if left == right:
                continue
            span = slice(starts[predicted], ends[predicted])
            centre = ranks(span.stop-span.start, right-left)+left
            ids = (centre[:, None]+OFFSETS).clip(left, right-1)
            # Require support for the natural vowel at the matched phone phase.
            targets[span] = mel[ids]
            eligible[span] = voice[centre] & (mel[centre].max(-1) > -5.)
        frames = x[None].cuda()
        valid = torch.ones(frames.shape[:2], device=frames.device, dtype=torch.bool)
        base, _, _, logits, _ = net(frames, valid)
        eligible &= (logits[0].cpu().numpy() > 0)
        cache.append((key, name, hidden.pop()[0].half().cpu(), base[0].half().cpu(),
                      torch.from_numpy(targets), torch.from_numpy(eligible), torch.from_numpy(word_clock)))
    capture.remove()
    torch.save(dict(parent=digest(BASE), rows=cache), output)
    for fold in (0, 1):
        part = [r for r in cache if split(r[1]) == fold]
        print("split", fold, "passages", len(part), "vowel frames", sum(int(r[-2].sum()) for r in part),
              flush=True)


def differences(x, y):
    """Measure smoothed log-mel error and within-band transport in mel bins."""
    error = envelope(centred(x-y))
    smooth_x, smooth_y = envelope(x), envelope(y)
    parts = []
    for left, right in zip(BANDS[:-1], BANDS[1:], strict=True):
        a = (smooth_x[..., left:right]*2).softmax(-1).cumsum(-1)
        b = (smooth_y[..., left:right]*2).softmax(-1).cumsum(-1)
        parts.append((a-b).abs().sum(-1))
    return error.abs().mean(-1), torch.stack(parts).mean(0)


def terms(mel, targets, active):
    # Weight by the local envelope only. All alternatives stay inside the same vowel.
    envelope_error, shift = differences(mel[:, :, None], targets)
    penalty = mel.new_tensor(OFFSETS.tolist()).square()*.025
    mix = (-(envelope_error+penalty)/.10).detach().softmax(-1)
    shape = average((envelope_error*mix).sum(-1), active)
    transport = average((shift*mix).sum(-1), active)
    level = average((mel-targets[:, :, 2]).mean(-1).abs(), active)
    return torch.stack((shape, transport, level))


def corrected_mel(model, hidden, mel, valid):
    return mel+envelope(model(hidden, mel, valid)-mel)


@torch.no_grad()
def assess(model, packs):
    scores = []
    for hidden, mel, target, active, _, valid, _ in packs:
        output = corrected_mel(model, hidden, mel, valid) if model else mel
        departure = (output-mel).abs().mean().unsqueeze(0)
        scores.append(torch.cat((terms(output, target, active), departure)))
    return torch.stack(scores).mean(0)


def fit(cache, output):
    data = torch.load(cache, weights_only=True, map_location="cpu")
    if data["parent"] != digest(BASE):
        raise ValueError("Training cache belongs to a different reader")
    groups = [[], []]
    for _, name, *row in data["rows"]:
        groups[split(name)].append(tuple(value.cuda() for value in row))
    fitting, inner = groups
    valid = [batch(inner[i:i+4]) for i in range(0, len(inner), 4)]
    decoder = VocosDecoder("cuda").network.requires_grad_(False)
    parent = torch.load(BASE, weights_only=True, map_location="cpu")
    report = {"base": assess(None, valid).tolist(), "fits": {}}
    print("base", report["base"], flush=True)
    for mode, transport, wave in (("envelope", 0., 0.), ("transport", .24, 0.), ("wave", .24, .35)):
        for seed in SEEDS:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = Acoustic(parent["width"], "direct", 96, limit=LIMIT).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=.0006, fused=True)
            best = float("inf")
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            marks = {}
            for step in range(1, STEPS[-1]+1):
                model.train()
                items = [fitting[i] for i in rng.integers(len(fitting), size=4)]
                hidden, mel, target, active, _, padding, lengths = batch(items)
                output_mel = corrected_mel(model, hidden, mel, padding)
                shape, drift, level = terms(output_mel, target, active)
                deviation = (output_mel-mel).square().mean(-1)
                hold = .25*average(deviation, padding)+.65*average(deviation, padding & ~active)
                loss = shape+transport*drift+.1*level+hold
                if wave and step%4 == 0:
                    n = int(lengths[0])
                    audio = decoder(move_centres(output_mel[:1, :n]).transpose(1, 2))
                    decoded = spectrum(audio)[:, :n]
                    audible = active[:1, :n].clone()
                    audible[:, :4] = audible[:, -4:] = False
                    decoded_shape, decoded_drift, decoded_level = terms(decoded, target[:1, :n], audible)
                    loss += wave*(decoded_shape+transport*decoded_drift+.1*decoded_level)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                if step in STEPS:
                    score = assess(model.eval(), valid)
                    metric = float(score @ score.new_tensor(SELECTION_WEIGHTS))
                    if not np.isfinite(metric):
                        raise ValueError("Nonfinite inner metric")
                    marks[step] = score.tolist()
                    print(mode, seed, step, marks[step], flush=True)
                    if metric < best:
                        best = metric
                        weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                        config = dict(mode="direct", width=96, shape="envelope", limit=LIMIT,
                                      seed=seed, step=step, weights=weights)
            path = output/f"{mode}-{seed}"
            path.mkdir()
            torch.save(dict(parent, acoustic=config), path/"attention.pt")
            report["fits"][path.name] = dict(curve=marks, step=config["step"], seconds=time.monotonic()-start,
                                             peak_mib=torch.cuda.max_memory_allocated()//2**20)
    (output/"training.json").write_text(json.dumps(report, indent=2)+"\n")


def select(fitting, output, pitch):
    """Choose one seed per arm using only the recorded inner selection scores."""
    runs = json.loads((fitting/"training.json").read_bytes())["fits"]
    parent = torch.load(pitch, weights_only=True, map_location="cpu")
    if "word_accents" not in parent or "acoustic" in parent:
        raise ValueError("Expected a word-pitch checkpoint without an acoustic residual")
    output.mkdir()
    selection = {}
    for mode in ("envelope", "transport", "wave"):
        candidates = {}
        for name, run in runs.items():
            if name.startswith(mode+"-"):
                candidates[name] = np.dot(run["curve"][str(run["step"])], SELECTION_WEIGHTS)
        if not candidates:
            raise ValueError(f"No inner scores for {mode}")
        name = min(candidates, key=candidates.get)
        trial = torch.load(fitting/name/"attention.pt", weights_only=True, map_location="cpu")
        if (trial["vocab"] != parent["vocab"] or trial["net"].keys() != parent["net"].keys() or
                not all(torch.equal(weights, parent["net"][key]) for key, weights in trial["net"].items())):
            raise ValueError("Pitch and acoustic trials use different base readers")
        target = output/mode
        target.mkdir()
        torch.save(dict(parent, acoustic=trial["acoustic"]), target/"attention.pt")
        selection[mode] = name
    (output/"selection.json").write_text(json.dumps(selection, indent=2)+"\n")
    print(selection, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("prepare", "fit", "select"))
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--pitch", type=Path, help="Fixed pitch baseline for select")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.mode == "prepare":
        prepare(args.input, args.output)
    elif args.mode == "fit":
        args.output.mkdir()
        fit(args.input, args.output)
    else:
        if args.pitch is None:
            cli.error("select requires --pitch")
        select(args.input, args.output, args.pitch)
