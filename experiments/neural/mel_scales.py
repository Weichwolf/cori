# SPDX-License-Identifier: GPL-3.0-only
"""Compare frame correction, coarse loss, and explicit coarse Mel conditioning."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from experiments.neural.retime_data import matches, panel, ranks, reference, retime, split
from experiments.neural.spectral_clock import average, digest
from inference.cli import WORK, frame_inputs, load_network, read_lexicon
from inference.models.reading_mel_scales import MelScales, mean_by_group, speech_groups
from inference.models.vocoder import RATE, STEP


MODES = ("frame", "auxiliary", "hierarchy")
SEEDS = (871, 872)
LIMIT = .8


def targets(features, ends, spans, pairs, mel, labels, onset, idx):
    recorded = dict(pairs)
    word_ids = onset.cumsum()-1
    inside = (idx >= 0) & (idx < len(labels))
    source_ids = idx[inside]
    active = labels[source_ids] != "#"
    source_words = word_ids[source_ids]
    source_mel = mel[inside].astype(np.float32)
    buffers = np.zeros((len(features), 3, 80), np.float16)
    keep = np.zeros(len(features), dtype=bool)
    for phone, interval in spans:
        start, stop = ends[phone:phone+2]
        original = mel[interval].astype(np.float32)
        word = word_ids[recorded[phone]]
        word_mel = source_mel[active & (source_words == word)]
        # Every matched phone contributes to its finer scale and the original word mean.
        buffers[start:stop, 0] = original[ranks(stop-start, len(original))]
        buffers[start:stop, 1] = word_mel.mean(0)
        buffers[start:stop, 2] = original.mean(0)
        keep[start:stop] = True
    return torch.from_numpy(buffers), torch.from_numpy(keep)


@torch.inference_mode()
def prepare(model, output, decoder_input=False):
    state = torch.load(model, weights_only=True, map_location="cpu")
    if ({"mel_scales", "decoder_mel_scales", "questions"} & state.keys()
            or "prominence" not in state):
        raise ValueError("Expected a parent with the standard phone and prominence clock")
    net = load_network(state).cuda()
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    silence = state["vocab"]["#"]
    rows = [[], []]
    hidden = []
    layer = net.back[0] if decoder_input else net.mel[0]
    hook = layer.register_forward_pre_hook(lambda _, inputs: hidden.append(inputs[0]))
    for key, name, group, text, _ in panel():
        frames = (group[-1][1]-group[0][0])*RATE/(100*STEP)
        if not 90 <= frames <= 650:
            continue
        x = frame_inputs(net, text, lex, state)[0].numpy()
        labels, onset, actual, mel, idx, _ = reference(name, group, state["vocab"])
        starts = x[:, -1] < -1+2/(7*np.exp(x[:, -2]))
        pairs = list(matches(x[starts], actual, onset, labels, silence))
        clocks, spans = retime(x, pairs, idx)
        if not spans:
            continue
        for clock, (features, ends) in zip(rows, clocks, strict=True):
            specs, keep = targets(features, ends, spans, pairs, mel, labels, onset, idx)
            inputs = torch.from_numpy(features)[None].cuda()
            valid = torch.ones(inputs.shape[:2], dtype=torch.bool, device=inputs.device)
            hidden.clear()
            base, _, pitch, voice, _ = net(inputs, valid)
            groups = speech_groups(inputs, valid, silence)
            extras = (inputs[0].cpu(), pitch[0].cpu(), voice[0].cpu()) if decoder_input else ()
            clock.append((key, split(name), hidden.pop()[0].half().cpu(), base[0].half().cpu(),
                          specs, (keep & groups[2][0].cpu()), *(a[0].cpu() for a in groups), *extras))
    hook.remove()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(parent=digest(model), clocks=rows, decoder_input=decoder_input), output)
    for name, clock in zip(("text", "aligned"), rows, strict=True):
        for split_id in (0, 1):
            group = [r for r in clock if r[1] == split_id]
            print(name, split_id, len(group), sum(int(r[5].sum()) for r in group), flush=True)


def batch(rows):
    hidden, mel, specs, keep, words, phones, speech = (
        pad_sequence(field, batch_first=True) for field in zip(*rows, strict=True)
    )
    return hidden.float(), mel.float(), specs.float(), keep, words, phones, speech


def group_error(output, target, ids, mask):
    error, count = mean_by_group(output-target, ids, mask)
    return average(error.abs().mean(-1), count > 0)


def losses(model, pack):
    hidden, mel, targets, keep, words, phones, speech = pack
    if model is None:
        frame, word, phone = mel, mel, mel
    else:
        frame, word, phone = model.predictions(hidden, mel, words, phones, speech)
    frame_target, word_target, phone_target = targets.unbind(2)
    error = frame-frame_target
    envelope = average((error-error.mean(-1, keepdim=True)).abs().mean(-1), keep)
    frame_loss = average(error.abs().mean(-1), keep)
    word_loss = group_error(word, word_target, words, keep)
    phone_loss = group_error(phone, phone_target, phones, keep)
    hold = average((frame-mel).square().mean(-1), speech)
    return torch.stack((frame_loss, envelope, word_loss, phone_loss, hold))


@torch.inference_mode()
def assess(model, panels):
    return [torch.stack([losses(model, row) for row in rows]).mean(0).tolist() for rows in panels]


def fit(model, cache, output, steps):
    packed = torch.load(cache, map_location="cpu", weights_only=True)
    if packed["parent"] != digest(model) or packed.get("decoder_input"):
        raise ValueError("The cache belongs to a different parent")
    parent = torch.load(model, map_location="cpu", weights_only=True)
    train, inner = [], []
    for clock in packed["clocks"]:
        partitions = [[tuple(t.cuda() for t in r[2:]) for r in clock if r[1] == i] for i in (0, 1)]
        train.append(partitions[0])
        inner.append([batch(partitions[1][j:j+4]) for j in range(0, len(partitions[1]), 4)])
    output.mkdir()
    report = {"parent": packed["parent"], "base": assess(None, inner), "fits": {}}
    print("base", report["base"], flush=True)
    points = sorted({min(n, steps) for n in (40, 120, 250, steps)})
    for mode in MODES:
        for seed in SEEDS:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net = MelScales(parent["width"], 96, parent["vocab"]["#"], mode == "hierarchy", LIMIT).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=.00055, fused=True)
            times, best = {}, float("inf")
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            for step in range(1, steps+1):
                net.train()
                pool = train[step%2]
                pack = batch([pool[j] for j in rng.integers(0, len(pool), 6)])
                frame, envelope, word, phone, hold = losses(net, pack)
                loss = frame+.25*envelope+.12*hold
                if mode != "frame":
                    loss = loss+.30*word+.30*phone
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step()
                if step not in points:
                    continue
                scores = assess(net.eval(), inner)
                times[step] = scores
                metric = sum(.75*s[0]+.25*s[1] for s in scores)/len(scores)
                if not math.isfinite(metric):
                    raise ValueError(f"Nonfinite selection score for {mode} at step {step}")
                print(mode, seed, step, scores, flush=True)
                if metric < best:
                    best = metric
                    weights = {key: value.cpu().clone() for key, value in net.state_dict().items()}
                    config = dict(width=96, hierarchic=mode == "hierarchy", limit=LIMIT,
                                  weights=weights, step=step, seed=seed)
            name = f"{mode}-{seed}"
            torch.save(dict(parent, mel_scales=config), output/(name+".pt"))
            report["fits"][name] = dict(curve=times, metric=best, step=config["step"],
                                      seconds=time.monotonic()-start,
                                      parameters=sum(p.numel() for p in net.parameters()),
                                      peak_mib=torch.cuda.max_memory_allocated()//2**20)
    (output/"training.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path)
    sub = cli.add_subparsers(dest="action", required=True)
    prepare_cli = sub.add_parser("prepare")
    prepare_cli.add_argument("cache", type=Path)
    prepare_cli.add_argument("--decoder-input", action="store_true")
    fit_cli = sub.add_parser("fit")
    fit_cli.add_argument("cache", type=Path)
    fit_cli.add_argument("output", type=Path)
    fit_cli.add_argument("--steps", type=int, default=400)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.action == "prepare":
        prepare(args.parent, args.cache, args.decoder_input)
    else:
        if args.steps < 1:
            cli.error("Expected a positive number of updates")
        fit(args.parent, args.cache, args.output, args.steps)
