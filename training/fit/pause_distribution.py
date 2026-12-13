#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare point and ordinal sentence-pause prediction on chapter folds."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from experiments.neural.turn_data import aligned_inventory, training_data
from inference.models.reading_turns import (
    GAP_BINS, GAP_STEP, MAX_SECONDS, MIN_SECONDS, gap_quantile, inputs, network, seams,
)

SEEDS = (621, 622)
STEPS = (200, 400, 800)
QUANTILES = (.5, .45, .4)
MODELS = (
    ("point-original", "context", False, False),
    ("point-augmented", "context", False, True),
    ("ordinal-context", "context", True, True),
    ("ordinal-cohesion", "cohesion", True, True),
)


def observations(base, secret, seacole):
    records = []
    groups = (training_data(base), aligned_inventory(secret, "secret-agent"),
              aligned_inventory(seacole, "seacole"))
    for group in groups:
        for clip, text, gaps in group:
            for row in seams(text):
                ms = gaps[row[0]]
                if not row[1][3] and 0 <= ms <= 3500:
                    records.append((row, ms/1000, int(clip.split("-")[0])))
    rows, durations, tracks = zip(*records)
    return rows, torch.tensor(durations, device="cuda"), torch.tensor(tracks, device="cuda")


def fit(x, y, train, held, ordinal, seed, steps):
    torch.manual_seed(seed)
    net = network(x.shape[1], 32, GAP_BINS if ordinal else 1).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.004, fused=True)
    predictions = []
    if ordinal:
        boundaries = MIN_SECONDS+GAP_STEP*(torch.arange(GAP_BINS-1, device=x.device)+.5)
        earlier = (y[:, None] <= boundaries).float()
    for step in range(1, steps+1):
        net.train()
        batch = train[torch.randint(len(train), (256,), device=x.device)]
        values = net(x[batch])
        if ordinal:
            cdf = values.softmax(-1).cumsum(-1)[:, :-1]
            loss = F.mse_loss(cdf, earlier[batch])
        else:
            loss = F.smooth_l1_loss(values[:, 0], y[batch], beta=.10)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        if held is not None and step in STEPS:
            with torch.no_grad():
                values = net.eval()(x[held])
                values = values.softmax(-1).cumsum(-1) if ordinal else values[:, 0]
            predictions.append(values)
    return torch.stack(predictions) if held is not None else net.cpu().state_dict()


def scores(y, prediction, tracks):
    error = prediction-y
    short, long = y < .5, y >= .9
    per_book = [error[tracks//100 == book].abs().mean().item()*1000
                for book in (tracks//100).unique()]
    return dict(
        mae_ms=error.abs().mean().item()*1000,
        macro_book_mae_ms=sum(per_book)/len(per_book),
        p90_ms=torch.quantile(error.abs(), .9).item()*1000,
        overrun_ms=(error-.4).clamp_min(0).mean().item()*1000,
        underrun_ms=(-error-.4).clamp_min(0).mean().item()*1000,
        false_long=int((short & (prediction >= .9)).sum()),
        missed_long=int((long & (prediction < .5)).sum()),
    )


def objective(metrics):
    return metrics["mae_ms"]+.15*(metrics["overrun_ms"]+metrics["underrun_ms"])


def compare(root, rows, y, tracks, parent):
    feature = {mode: inputs(rows, mode, "cuda") for mode in ("context", "cohesion")}
    summaries, metrics, configs = {}, {}, {}
    for name, mode, ordinal, augmented in MODELS:
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        x = feature[mode]
        among = (tracks < 700) | augmented
        out = torch.empty((len(STEPS), len(y), GAP_BINS) if ordinal else (len(STEPS), len(y)), device="cuda")
        for fold in range(5):
            mask = tracks % 5 == fold
            training = (among & ~mask).nonzero().flatten()
            held = mask.nonzero().flatten()
            out[:, held] = torch.stack([fit(x, y, training, held, ordinal, seed, STEPS[-1])
                                        for seed in SEEDS]).mean(0)
        for quantile in QUANTILES if ordinal else (None,):
            key = f"{name}-{quantile:g}" if ordinal else name
            predictions = gap_quantile(out, quantile) if ordinal else out.clamp(MIN_SECONDS, MAX_SECONDS)
            curve = [scores(y, pred, tracks) for pred in predictions]
            best = min(range(len(curve)), key=lambda i: objective(curve[i]))
            result = curve[best]
            configs[key] = dict(mode=mode, ordinal=ordinal, quantile=quantile, augmented=augmented,
                                steps=STEPS[best])
            if ordinal:
                low, high = (gap_quantile(out[best], q) for q in (.25, .75))
                result.update(interquartile_coverage=((y >= low) & (y <= high)).float().mean().item(),
                              mean_interval_ms=(high-low).mean().item()*1000)
            metrics[key] = result
            summaries[key] = curve
            print(key, "selected", STEPS[best], {k: round(v, 3) for k, v in result.items()}, flush=True)
        print("GPU seconds", round(time.monotonic()-start, 2), "peak MiB",
              torch.cuda.max_memory_allocated()//2**20, flush=True)

    selected = min((name for name in metrics if name.startswith("ordinal")), key=lambda name: objective(metrics[name]))
    print("Selected ordinal", selected, flush=True)
    state = torch.load(parent, weights_only=True, map_location="cpu")
    for label, recipe in (("point", "point-augmented"), ("ordinal", selected)):
        cfg = configs[recipe]
        x = feature[cfg["mode"]]
        ids = torch.arange(len(y), device="cuda")
        states = [fit(x, y, ids, None, cfg["ordinal"], seed, cfg["steps"]) for seed in SEEDS]
        timing = {**cfg, "width": 32, "states": states, "within_paragraph": True}
        torch.save(dict(state, waveform_turns=timing), root/f"{label}.pt")

    result = dict(steps=STEPS, seeds=SEEDS, counts={str(i): int((tracks//100 == i).sum())
                                                  for i in (tracks//100).unique().tolist()},
                  short=int((y < .5).sum()), long=int((y >= .9).sum()),
                  selected=selected, metrics=metrics, curves=summaries, configs=configs)
    (root/"selection.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--base-gaps", type=Path, required=True)
    cli.add_argument("--secret-inventory", type=Path, required=True)
    cli.add_argument("--seacole-inventory", type=Path, required=True)
    cli.add_argument("--parent", type=Path, required=True)
    args = cli.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    args.output.mkdir()
    rows, y, tracks = observations(args.base_gaps, args.secret_inventory, args.seacole_inventory)
    fingerprint = sha256(json.dumps(list(zip(rows, y.tolist(), tracks.tolist()))).encode()).hexdigest()
    print(len(rows), "inventory sentence gaps", "SHA-256", fingerprint, flush=True)
    compare(args.output, rows, y, tracks, args.parent)
