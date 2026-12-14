# SPDX-License-Identifier: GPL-3.0-only
"""Adapt VITS word timing while testing a constraint on within-word durations."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.neural.vits_inventory_scale import digest, load_plan
from experiments.neural.vits_text_prior import load_model, padded
from experiments.neural.vits_word_timing import WordLabels, average, batch, block_sum, save
from inference.models.vocoder import RATE, STEP

ARMS = {"word-gaps": 0., "phone-shares": .65}
SEEDS = (1051, 1052)


def clock(parent):
    reader = load_model(parent)
    if reader.hparams.hop_length != STEP or not reader.model_g.use_sdp:
        raise ValueError("Expected the parent stochastic 256-sample VITS clock")
    return reader.model_g


def durations(predictor, hidden, valid):
    return predictor(hidden.float(), valid[:, None].float(), reverse=True, noise_scale=0.)[:, 0]


@torch.no_grad()
def prepare(args):
    from piper_tts.train.vits.utils import get_cache_id

    started = time.monotonic()
    model = clock(args.parent)
    plan, entries = load_plan(args.data, args.plan)
    labels = WordLabels(args.source, args.voice)
    folds, summary = [], {}
    for fold in ("full", "validation"):
        rows, skipped = [], Counter()
        for index in plan["groups"][fold]:
            item = entries[index]
            text = item["text"]
            key = get_cache_id(index+1, text)
            if (args.cache/f"{key}.txt").read_text() != text:
                raise ValueError(f"Piper cache text changed for {item['id']}")
            ids = torch.load(args.cache/f"{key}.phonemes.pt", map_location="cpu", weights_only=True)
            target, reason = labels(item, ids)
            if reason:
                skipped[reason] += 1
                continue
            rows.append(dict(id=item["id"], track=item["track"], ids=ids, **target))
        if not rows:
            raise ValueError(f"No audited timing labels for {fold}")
        rows.sort(key=lambda row: len(row["ids"]))
        for start in range(0, len(rows), 48):
            group = rows[start:start+48]
            tokens, valid = padded([row.pop("ids").cuda() for row in group])
            hidden, _, _, _ = model.enc_p(tokens, valid.sum(1))
            hidden = hidden.transpose(1, 2).half().float()
            prior = durations(model.dp, hidden.transpose(1, 2), valid)
            for row, features, logw in zip(group, hidden.cpu(), prior.cpu(), strict=True):
                count = len(row["mapping"])
                row["hidden"] = features[:count].half().contiguous()
                row["prior"] = logw[:count].clone()
        folds.append(rows)
        summary[fold] = dict(kept=len(rows), skipped=skipped,
                             books=Counter(row["track"]//100 for row in rows))
        print(fold, summary[fold], flush=True)
    metadata = dict(parent=digest(args.parent), inventory=plan["inventory"], plan=digest(args.plan),
                    voice=digest(args.voice), summary=summary)
    temporary = args.output.with_suffix(".tmp")
    torch.save(dict(folds=folds, meta=metadata), temporary)
    temporary.replace(args.output)
    print(f"Prepared in {time.monotonic()-started:.1f} seconds", flush=True)


def pack(rows):
    return batch(rows, "cuda", token_key="prior")


def count_frames(logw, scale):
    return (logw.exp()*scale).ceil().clamp_min(1.)


def calibrate(fitting):
    grid = torch.linspace(.85, 1.90, 106, device="cuda")
    word_error, utterance_error = torch.zeros_like(grid), torch.zeros_like(grid)
    for start in range(0, len(fitting), 48):
        _, prior, mapping, targets, valid, words, _ = pack(fitting[start:start+48])
        keep = words.gather(1, mapping)
        frames = count_frames(prior[None], grid[:, None, None])*valid
        word_ratio = (frames*keep).sum(-1)/(targets*words).sum(1)
        utterance_ratio = frames.sum(-1)/targets.sum(1)
        word_error += word_ratio.log().abs().sum(-1)
        utterance_error += utterance_ratio.log().abs().sum(-1)
    return tuple(round(float(grid[error.argmin()]), 2) for error in (word_error, utterance_error))


def phone_share_loss(counts, previous, mapping, targets, valid, words):
    # Center the log ratios within each supported word. A word-wide change
    # can alter its total duration without paying for a change in phone shares.
    change = counts.log()-previous.log()
    token_count = block_sum(torch.ones_like(counts), mapping, targets, valid)
    mean = block_sum(change, mapping, targets, valid)/token_count.clamp_min(1.)
    return average((change-mean.gather(1, mapping)).square(), words.gather(1, mapping) & valid)


@torch.no_grad()
def evaluate(net, validation, scale):
    sums = torch.zeros(7, device="cuda")
    for hidden, prior, mapping, targets, valid, words, gaps in validation:
        logw = prior if net is None else durations(net, hidden, valid)
        blocks = block_sum(count_frames(logw, scale), mapping, targets, valid)
        error = (blocks-targets).abs()*(1000*STEP/RATE)
        sums += torch.stack(((error*words).sum(), words.sum(), (error*gaps).sum(), gaps.sum(),
                             (blocks*words).sum(), (targets*words).sum(), blocks.sum()))
    reference = sum(unit[3].sum() for unit in validation)
    word_error, words, gap_error, gaps, word_time, word_target, total = sums.tolist()
    return dict(word_ms=word_error/words, gap_ms=gap_error/max(1, gaps),
                word_ratio=word_time/word_target, utterance_ratio=total/float(reference))


def fit_arm(parent, base, fitting, validation, scale, output, arm, seed, updates):
    started = time.monotonic()
    torch.manual_seed(seed)
    draws = np.random.default_rng(seed)
    net = deepcopy(base)
    parameters = [p for layer in (net.pre, net.convs, net.proj) for p in layer.parameters()]
    for parameter in parameters:
        parameter.requires_grad_(True)
    opt = torch.optim.AdamW(parameters, lr=.00007, fused=True)
    best, selected, curve = float("inf"), None, {}
    for step in range(1, updates+1):
        rows = [fitting[i] for i in draws.integers(len(fitting), size=24)]
        hidden, prior, mapping, targets, valid, words, gaps = pack(rows)
        logw = durations(net, hidden, valid)
        counts = (logw.exp()*scale+.5).clamp_min(1.)
        blocks = block_sum(counts, mapping, targets, valid)
        feasible = block_sum(torch.ones_like(counts), mapping, targets, valid)
        error = F.smooth_l1_loss(blocks.log1p(), targets.maximum(feasible).log1p(), beta=.3, reduction="none")
        totals = F.smooth_l1_loss(blocks.sum(1).log(), targets.sum(1).log(), beta=.3)
        drift = average((logw-prior).square(), valid)
        loss = average(error, words)+.25*average(error, gaps)+.20*totals+.06*drift
        if ARMS[arm]:
            previous = (prior.exp()*scale+.5).clamp_min(1.)
            loss = loss+ARMS[arm]*phone_share_loss(counts, previous, mapping, targets, valid, words)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        opt.step()
        if step not in (100, 320, updates):
            continue
        metrics = evaluate(net, validation, scale)
        curve[step] = metrics
        score = metrics["word_ms"]+.20*metrics["gap_ms"]
        if not np.isfinite(score):
            raise ValueError("Warm timing fit has a nonfinite validation score")
        if score < best:
            best, selected = score, step
            save(parent, net, output, stochastic=True)
        print(arm, seed, step, metrics, flush=True)
    return dict(step=selected, curve=curve, parameters=sum(p.numel() for p in parameters),
                seconds=time.monotonic()-started, checkpoint=digest(output))


def fit(args):
    data = torch.load(args.cache, map_location="cpu", weights_only=True, mmap=True)
    if data["meta"]["parent"] != digest(args.parent):
        raise ValueError("Timing features and prior must come from the supplied parent")
    fitting, validation = data["folds"]
    if {row["track"] for row in fitting} & {row["track"] for row in validation}:
        raise ValueError("Validation chapters overlap fitting")
    base = clock(args.parent).dp
    validation = [pack(validation[i:i+24]) for i in range(0, len(validation), 24)]
    scale, utterance_scale = calibrate(fitting)
    metrics = dict(parent=evaluate(None, validation, 1.), uniform=evaluate(None, validation, scale),
                   uniform_utterance=evaluate(None, validation, utterance_scale))
    args.output.mkdir(parents=True)
    print(f"Uniform scale {scale:.2f}", metrics, flush=True)
    report = dict(meta=data["meta"], scale=scale, utterance_scale=utterance_scale,
                  baselines=metrics, models={})
    for seed in SEEDS:
        for arm in ARMS:
            name = f"{arm}-{seed}"
            report["models"][name] = fit_arm(args.parent, base, fitting, validation, scale,
                                              args.output/f"{name}.ckpt", arm, seed, args.updates)
            (args.output/"fit.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare")
    for path in ("parent", "source", "data", "cache", "plan", "voice", "output"):
        preparation.add_argument(path, type=Path)
    training = commands.add_parser("fit")
    for path in ("parent", "cache", "output"):
        training.add_argument(path, type=Path)
    training.add_argument("--updates", type=int, default=700)
    args = cli.parse_args()
    if args.output.exists() or getattr(args, "updates", 1) < 1:
        cli.error("Expected a new output and a positive update budget")
    torch.set_num_threads(2)
    if args.command == "prepare":
        prepare(args)
    else:
        fit(args)
