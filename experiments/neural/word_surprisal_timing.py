# SPDX-License-Identifier: GPL-3.0-only
"""Compare lexical information for redistributing a fixed clause speech budget."""

import argparse
from itertools import groupby
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from experiments.neural.spectral_clock import digest
from experiments.neural.word_surprisal_trials import MODES, SEEDS, inputs
from inference.models.reading_prominence import WIDTH
from inference.models.reading_shape import membership
from inference.models.reading_word_timing import WordTiming


def duration_labels(source, units, words):
    frames = source["idx"][units[0][0]:units[-1][1]]
    word = source["onset"].cumsum()[frames]-source["onset"][:units[0][2]].sum()-1
    active = (word >= 0) & (source["labels"][frames] != "#")
    durations = np.bincount(word[active], minlength=words)*10.
    if len(durations) != words or (durations <= 0).any():
        raise ValueError("Duration labels do not match the exact spoken words")
    return torch.tensor(durations, dtype=torch.float32)


def collect(controls, features):
    train, held, i = [], [], 0
    for (folder, name), group in groupby(controls["rows"], key=lambda row: row[:2]):
        with np.load(Path(folder)/"control-all"/f"{name}.npz") as raw:
            source = {k: raw[k] for k in ("idx", "onset", "labels")}
        for _, _, parts, validation, x, base in group:
            rows = held if validation else train
            rows.append((x, base[:, 0], duration_labels(source, parts, len(x)), features["features"][i],
                         int(name.partition("-")[0])//100))
            i += 1
    if i != len(features["features"]):
        raise ValueError("Unexpected number of timing feature rows")
    return train, held


def batch(rows):
    x, base, wanted, info = (pad_sequence(t, batch_first=True).cuda()
                            for t in zip(*(row[:4] for row in rows), strict=True))
    book = torch.tensor([row[4] for row in rows], device=x.device)
    return x, base, wanted, info, book


def terms(x, base, original, log_change):
    valid = base > 0.
    clauses = membership(x[..., WIDTH-5], valid)
    scale = clauses.to(base.dtype)
    budget = (scale @ base[..., None]).squeeze(-1)
    desired_budget = (scale @ original[..., None]).squeeze(-1)
    wanted = original*budget/desired_budget.clamp_min(1)
    resized = base*log_change.exp()
    after_budget = (scale @ resized[..., None]).squeeze(-1)
    resized = resized*budget/after_budget.clamp_min(1)
    error = (resized.clamp_min(10)/wanted.clamp_min(10)).log()
    costs = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none", beta=.12)
    objective = ((costs+.12*log_change.square())*valid).sum()/valid.sum().clamp_min(1)
    return objective, (resized-wanted).abs()*valid, valid


@torch.inference_mode()
def assess(models, held, mode):
    all_error, counts, high_error, high_counts = 0., 0, 0., 0
    for x, base, target, info, _ in held:
        valid = base > 0.
        if models:
            prediction = torch.stack([m(inputs(x, info, mode), valid) for m in models]).mean(0)
        else:
            prediction = torch.zeros_like(base)
        _, error, usable = terms(x.float(), base, target, prediction)
        high = usable & (info[..., 2] > .5)
        all_error += error.sum()
        counts += usable.sum()
        high_error += (error*high).sum()
        high_counts += high.sum()
    return [float(all_error/counts), float(high_error/high_counts.clamp_min(1)), int(high_counts)]


def fit(args):
    original = torch.load(args.controls, weights_only=True, map_location="cpu", mmap=True)
    information = torch.load(args.features, weights_only=True, map_location="cpu", mmap=True)
    parent = torch.load(args.parent, weights_only=True, map_location="cpu")
    if (original["parent"] != information["parent"] or digest(args.parent) != original["parent"]
            or digest(args.controls) != information["controls"]):
        raise ValueError("Expected the timing parent's exact frozen text features")
    pitch = torch.load(args.contour, weights_only=True, map_location="cpu")
    if any(not torch.equal(value, pitch["net"][key]) for key, value in parent["net"].items()):
        raise ValueError("The contour and timing parent acoustic networks differ")
    fitting, held = collect(original, information)
    train = batch(fitting)
    x, base, y, info, books = train
    validation = [batch(held[i:i+96]) for i in range(0, len(held), 96)]
    weights = torch.bincount(books)[books].float().rsqrt()
    report = dict(train=len(fitting), held=len(held), baseline=assess([], validation, None), fits={})
    print("Reference", report, flush=True)
    args.output.mkdir(parents=True)
    for mode in MODES:
        ensemble, runs = [], {}
        for seed in SEEDS:
            torch.manual_seed(seed)
            head = WordTiming().cuda()
            optimizer = torch.optim.AdamW(head.parameters(), lr=.00045, fused=True)
            sampler = torch.Generator(device="cuda").manual_seed(seed+1000)
            best, curve = float("inf"), {}
            start = time.monotonic()
            for step in range(1, args.steps+1):
                ids = torch.multinomial(weights, 64, replacement=True, generator=sampler)
                bx, bb, by, bi = x[ids].float(), base[ids], y[ids], info[ids]
                prediction = head.train()(inputs(bx, bi, mode), bb > 0.)
                loss, _, _ = terms(bx, bb, by, prediction)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
                optimizer.step()
                if step not in {min(100, args.steps), min(400, args.steps), args.steps}:
                    continue
                metrics = assess([head.eval()], validation, mode)
                curve[step] = metrics
                if not np.isfinite(metrics[0]):
                    raise ValueError("Nonfinite internal timing error")
                if metrics[0] < best:
                    best, selected = metrics[0], step
                    chosen = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                print(mode, seed, step, [round(value, 3) for value in metrics], flush=True)
            head.load_state_dict(chosen)
            ensemble.append(head.eval())
            runs[seed] = dict(step=selected, seconds=time.monotonic()-start, curve=curve)
        report["fits"][mode] = dict(runs=runs, metrics=assess(ensemble, validation, mode))
        timing = dict(information=mode, frequency=information["frequency"],
                      states=[{k: v.cpu() for k, v in head.state_dict().items()} for head in ensemble])
        torch.save(dict(pitch, word_accents=dict(pitch["word_accents"], timing=timing)), args.output/f"{mode}.pt")
        (args.output/"results.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "contour", "controls", "features", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--steps", type=int, default=1000)
    args = cli.parse_args()
    if args.steps < 1:
        cli.error("Expected a positive update budget")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    fit(args)
