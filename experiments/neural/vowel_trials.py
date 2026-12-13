#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare identical localized acoustic fits with and without corrected said labels."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK, load_network, read_lexicon
from training.corpus.clause_batches import load, Batches
from training.corpus.splits import VALID
from inference.models.reading_vowel import revise, Vowel


def subset(rows, selector, batches):
    present = selector.matches(rows)[:, 1].long().cumsum(0)
    groups = {}
    for width, spans in batches.groups.items():
        a, n = spans.unbind(1)
        keep = present[a+n-1] > torch.where(a > 0, present[a-1], 0)
        if keep.any():
            groups[int(width)] = spans[keep].tolist()
    return Batches(groups, "cuda")


def errors(net, data, ids, selector):
    valid = ids >= 0
    x = data[1][ids][..., :-1].float().masked_fill(~valid[..., None], 0)
    y = data[2][ids].float()
    selected = selector.matches(x)
    mel, dur, *_ = net(x, valid)
    weight = selected[..., 1].float()+.25*selected.any(-1)
    spectral = ((mel-y).abs().mean(-1)*weight).sum()/weight.sum().clamp_min(1)
    clock = x[..., -2]
    weights = selected[..., 1].float()*(-clock).exp()
    timing = ((dur-clock).abs()*weights).sum()/weights.sum().clamp_min(.001)
    return torch.stack([spectral, timing])


def fit(state, data, held, folder, seed, steps, module=Vowel, name="vowel"):
    net = load_network(state).requires_grad_(False)
    selector = module(state["vocab"])
    setattr(net, name, selector)
    net.cuda()
    training = subset(data[1], selector, data[3])
    opt = torch.optim.AdamW(selector.parameters(), lr=.045)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.002)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    folder.mkdir()
    print(folder.name, len(training.choices), flush=True)
    torch.cuda.reset_peak_memory_stats()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    for step in range(steps+1):
        if step:
            opt.zero_grad(set_to_none=True)
            spec, clock = errors(net, data, training.sample(4096, rng), selector)
            (spec+.25*clock+.02*selector.change.square().mean()).backward()
            opt.step()
            schedule.step()
        if step%100 == 0 or step == steps:
            with torch.no_grad():
                score = torch.stack([errors(net, held, ids, selector) for ids in held[-1]]).mean(0)
            print(folder.name, step, score.tolist(), float(selector.change.detach().norm()), flush=True)
    end.record()
    end.synchronize()
    print(folder.name, "seconds", round(start.elapsed_time(end)/1000, 2),
          "peak MiB", torch.cuda.max_memory_allocated()//2**20, flush=True)
    torch.save({**state, name: selector.state_dict(), name+"_seed": seed, name+"_steps": steps},
               folder/"attention.pt")


def validation(data, selected):
    print("held", len(selected.choices), flush=True)
    samples = []
    for width, spans in selected.groups.items():
        clock = torch.arange(width, device="cuda")
        a, n = spans.unbind(1)
        samples.extend(torch.where(clock < n[:, None], a[:, None]+clock, -1).split(1))
    return (*data[:3], samples)


def read(state, corrected):
    data = load(WORK/"control-all", WORK/"clause-units.json", "cuda", VALID, WORK/"mel22",
                revise=revise if corrected else None)
    if data[0] != state["vocab"]:
        raise ValueError("Incompatible vocabulary")
    return data


def select(output):
    """Keep the localized fit and the independently audited dictionary repairs."""
    state = torch.load(output/"clean347/attention.pt", map_location="cpu", weights_only=True)
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    variants = state["pronunciations"].copy()
    for word in ("children", "grandchildren", "stepchildren"):
        phones = variants.get(word, lex[word])
        if phones[-6:] == ("tʃ", "ɪ", "l", "d", "ə", "n"):
            variants[word] = phones[:-2]+("ɹ", "ə", "n")
    # The inventory uses the expanded second syllable eight times out of nine.
    if variants.get("circle", lex["circle"]) == ("s", "ɜ", "k", "ɫ̩"):
        variants["circle"] = ("s", "ɜ", "k", "ə", "l")
    (output/"selected").mkdir()
    torch.save(dict(state, pronunciations=variants), output/"selected/attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=[347, 348])
    cli.add_argument("--steps", type=int, default=300)
    args = cli.parse_args()
    if args.steps < 1:
        cli.error("Expected positive training steps")
    torch.set_num_threads(1)
    state = torch.load(WORK/"context/attention.pt", map_location="cpu", weights_only=True)
    args.output.mkdir()
    clean = read(state, True)
    selected = subset(clean[1], Vowel(state["vocab"]).cuda(), clean[4])
    held = validation(clean, selected)
    for name, data in (("clean", clean), ("raw", None)):
        if data is None:
            data = read(state, False)
        for seed in args.seeds:
            fit(state, data, held, args.output/f"{name}{seed}", seed, args.steps)
    if 347 in args.seeds:
        select(args.output)
