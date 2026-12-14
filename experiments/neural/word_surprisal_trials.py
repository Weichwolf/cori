# SPDX-License-Identifier: GPL-3.0-only
"""Test contextual word surprisal against lexical frequency for Cori's accents."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from experiments.neural.spectral_clock import digest
from experiments.neural.word_label_trials import CENTS
from experiments.neural.word_pitch_contours import losses, padded
from inference.models.reading_word_accent import WordAccent
from inference.models.reading_word_surprisal import INFORMATION_WIDTH, information_features, surprisal

SEEDS = (981, 982)
MODES = ("frequency", "surprisal")


def clauses_from_units(units):
    return [(unit[4], unit[5], "" if index == 0 else units[index-1][5])
            for index, unit in enumerate(units)]


def attach(rows, info):
    return torch.cat((rows[..., :-4], info, rows[..., -4:]), dim=-1)


def prepare(args):
    original = torch.load(args.controls, weights_only=True, map_location="cpu", mmap=True)
    labels = torch.load(args.labels, weights_only=True, map_location="cpu", mmap=True)
    fingerprint = digest(args.parent)
    if original["parent"] != fingerprint or labels["parent"] != fingerprint:
        raise ValueError("Surprisal needs the frozen text controls and labels of the exact reader")
    parts = []
    counts = Counter()
    for (_, name, units, held, x, base), (flag, book, lx, lb, _) in zip(
            original["rows"], labels["rows"], strict=True):
        if (flag != held or book != int(name.split("-")[0])//100
                or not torch.equal(lx, x) or not torch.equal(lb, base)):
            raise ValueError(f"Frozen features and labels differ at {name}")
        sentences = clauses_from_units(units)
        parts.append(sentences)
        if not held:
            counts.update(word for words, _, _ in sentences for word in words)
    info = []
    started = time.monotonic()
    for begin in range(0, len(parts), 40):
        group = parts[begin:begin+40]
        rates = surprisal(group, "cuda")
        info.extend(information_features(words, counts, "cpu", measured).contiguous()
                    for words, measured in zip(group, rates, strict=True))
        if begin % 400 == 0:
            print("Masked text", min(begin+40, len(parts)), "of", len(parts), flush=True)
    ids = [i for i, row in enumerate(labels["rows"]) if row[0]][::37][:40]
    samples = [parts[i] for i in ids]
    exact = surprisal(samples, "cuda", stride=1000)
    baseline = torch.cat([info[i][:, 1]*5 for i in ids])
    single = torch.cat(exact).cpu()
    mae = (baseline-single).abs().mean().item()
    correlation = torch.corrcoef(torch.stack((baseline, single)))[0, 1].item()
    print(len(parts), "units;", len(counts), "fitting word types;",
          len(single), "checked words; masked batch versus single-word MAE / correlation",
          round(mae, 4), round(correlation, 4), flush=True)
    torch.save(dict(parent=fingerprint, controls=digest(args.controls), labels=digest(args.labels), features=info,
                    frequency=dict(counts), masked_check=dict(words=len(single), mae=mae, r=correlation),
                    seconds=time.monotonic()-started), args.output)


def bundles(rows, extra):
    x, base, y, books = padded(rows)
    info = pad_sequence(extra, batch_first=True).cuda()
    return x, base, y, info, books


def inputs(x, info, mode):
    if mode == "frequency":
        info = F.pad(info[..., :1], (0, 2))
    return attach(x.float(), info)


@torch.inference_mode()
def assess(ensemble, cases, mode=None):
    totals = []
    high = []
    for x, base, y, info, _ in cases:
        valid = base[..., 0] > 0
        rows = x.float() if mode is None else inputs(x, info, mode)
        delta = torch.stack([model(rows, valid) for model in ensemble]).mean(0)
        totals.append(losses(x.float(), base, y, delta)[1])
        supported = (base[..., 3:5] >= 2) & (y[..., 1] >= 2)
        salient = (info[..., 2] > .5)[..., None] & supported
        if delta.ndim == 2:
            delta = delta[..., None]
        error = (base[..., 1:3]+delta-y[..., 0]).abs()
        high.append(torch.stack(((error*salient).sum(), salient.sum())))
    stats = torch.stack(totals).sum(0)
    stress = torch.stack(high).sum(0)
    return (stats[:2]*CENTS/stats[2:].clamp_min(1)).tolist()+[
        float(CENTS*stress[0]/stress[1].clamp_min(1)), int(stress[1])]


def load_head(weights, contour, *, information=False):
    head = WordAccent(contour=contour, information=information).cuda()
    if information:
        weights = dict(weights)
        key = "project.0.weight"
        weights[key] = F.pad(weights[key], (0, INFORMATION_WIDTH))
    head.load_state_dict(weights)
    return head.eval()


def fit(args):
    state = torch.load(args.parent, weights_only=True, map_location="cpu")
    warm = torch.load(args.warm, weights_only=True, map_location="cpu")
    if any(not torch.equal(v, warm["net"][key]) for key, v in state["net"].items()):
        raise ValueError("The warm contour and the parent acoustic networks differ")
    label_data = torch.load(args.labels, weights_only=True, map_location="cpu", mmap=True)
    cached = torch.load(args.features, weights_only=True, map_location="cpu", mmap=True)
    if (digest(args.parent) != cached["parent"] or label_data["parent"] != cached["parent"]
            or cached["labels"] != digest(args.labels)):
        raise ValueError("Expected word information from this exact frozen label cache")
    train, held = [], []
    for row, info in zip(label_data["rows"], cached["features"], strict=True):
        (held if row[0] else train).append((row, info))
    training = bundles(*zip(*train, strict=True))
    validation = [bundles(*zip(*held[i:i+96], strict=True)) for i in range(0, len(held), 96)]
    source = warm["word_accents"]
    cold = state["word_accents"]
    parents = [load_head(weights, cold.get("contour", False)) for weights in cold["states"]]
    before = [load_head(weights, source["contour"]) for weights in source["states"]]
    x, base, target, information, books = training
    weights = torch.bincount(books)[books].float().rsqrt()
    args.output.mkdir(parents=True)
    report = dict(parent=assess(parents, validation), warm=assess(before, validation),
                  train=len(train), held=len(held), fits={})
    print("References", report, flush=True)
    for mode in MODES:
        models, runs = [], {}
        for seed, initial, frozen in zip(SEEDS, source["states"], before, strict=True):
            torch.manual_seed(seed)
            head = load_head(initial, True, information=True)
            optimizer = torch.optim.AdamW(head.parameters(), lr=.00030, fused=True)
            sampler = torch.Generator(device="cuda").manual_seed(seed+1000)
            start = time.monotonic()
            best, curve = float("inf"), {}
            for step in range(1, args.steps+1):
                head.train()
                ii = torch.multinomial(weights, 64, replacement=True, generator=sampler)
                word, clock, labels, info = x[ii].float(), base[ii], target[ii], information[ii]
                valid = clock[..., 0] > 0
                guess = head(inputs(word, info, mode), valid)
                total, _ = losses(word, clock, labels, guess)
                with torch.no_grad():
                    original = frozen(word, valid)
                total = total+.12*(guess-original).square().sum()/valid.sum().clamp_min(1)
                optimizer.zero_grad(set_to_none=True)
                total.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
                optimizer.step()
                if step not in {min(100, args.steps), min(400, args.steps), args.steps}:
                    continue
                results = assess([head.eval()], validation, mode)
                curve[step] = results
                score = results[0]+.25*results[1]
                if not np.isfinite(score):
                    raise ValueError("Nonfinite internal pitch score")
                if score < best:
                    best, selected = score, step
                    candidate = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                print(mode, seed, step, [round(x, 3) for x in results], flush=True)
            head.load_state_dict(candidate)
            models.append(head.eval())
            runs[seed] = dict(selected=selected, seconds=time.monotonic()-start, curve=curve)
        config = dict(contour=True, information=mode, frequency=cached["frequency"],
                      states=[{k: v.cpu() for k, v in h.state_dict().items()} for h in models], seeds=SEEDS)
        report["fits"][mode] = dict(runs=runs, metrics=assess(models, validation, mode))
        torch.save(dict(state, word_accents=config), args.output/f"{mode}.pt")
        (args.output/"results.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    make = commands.add_parser("prepare")
    for name in ("parent", "controls", "labels", "output"):
        make.add_argument(name, type=Path)
    make.set_defaults(run=prepare)
    train = commands.add_parser("fit")
    for name in ("parent", "warm", "labels", "features", "output"):
        train.add_argument(name, type=Path)
    train.add_argument("--steps", type=int, default=1000)
    train.set_defaults(run=fit)
    args = cli.parse_args()
    if args.run is fit and args.steps < 1:
        cli.error("Expected a positive update budget")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    args.run(args)
