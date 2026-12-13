#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare printed pause distributions predicted from neighboring clauses."""

import argparse
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK
from training.corpus.splits import VALID
from inference.models.reading_gaps import BINS, STEP_MS, median, network as baseline
from inference.frontend.clauses import MARKS
from training.fit.reading_gaps import collect
from inference.models.reading_punctuation import features, network


def data(sentence=False):
    rows = collect(WORK/"four-books", contextual=True, sentence=sentence)
    tracks, marks, raw, gaps, pairs = zip(*rows)
    held = torch.tensor([t in VALID for t in tracks])
    labels = torch.tensor([MARKS.index(m) for m in marks])
    return features(raw, pairs, "cuda"), torch.tensor(gaps), labels, held


CHECKS = (1, 2, 4, 8, 12, 16, 24, 32)
MODES = {"lexical": (0, 64), "mark": (1, 64), "pair": (3, 64), "wide": (3, 192)}


def fit(x, times, test, width, seed):
    torch.manual_seed(seed)
    net = network(x.size(1), width).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.05, fused=True)
    labels = (times/STEP_MS).round().long().clamp(0, BINS-1)
    cdf = (torch.arange(BINS-1, device="cuda") >= labels[:, None]).float()
    checkpoints, scores = [], []
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda.reset_peak_memory_stats()
    start.record()
    for epoch in range(1, CHECKS[-1]+1):
        net.train()
        for ids in torch.randperm(len(x), device="cuda").split(512):
            z = net(x[ids])
            delta = z.softmax(-1).cumsum(-1)[:, :-1]-cdf[ids]
            loss = delta.square().sum(1).mean()+.2*F.cross_entropy(z, labels[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in CHECKS:
            with torch.no_grad():
                scores.append(net.eval()(test).softmax(-1).cpu())
                checkpoints.append({k:v.cpu() for k,v in net.state_dict().items()})
    end.record()
    end.synchronize()
    print("fit", seed, round(start.elapsed_time(end)/1000, 2),
          torch.cuda.max_memory_allocated()//2**20, flush=True)
    return checkpoints, torch.stack(scores)


def metrics(prob, ms, labels):
    prediction = median(prob)
    error = (prediction-ms).abs()
    comma = labels == MARKS.index(",")
    return [round(float(error[labels == i].mean()), 2) for i in range(len(MARKS))]+[
        int((comma & (ms <= 35) & (prediction > 35)).sum()),
        int((comma & (ms > 35) & (prediction <= 35)).sum()),
        round(float(error[comma].quantile(.9)), 2)]


def train(dataset, args):
    raw, times, marks, held = dataset
    base = torch.load(WORK/"breathsB/diction/attention.pt", weights_only=True, map_location="cpu")
    lexical = raw.shape[-1]-3*768
    ref = baseline(lexical)
    ref.load_state_dict(base["gaps"])
    print(MARKS, torch.bincount(marks[~held]), torch.bincount(marks[held]), flush=True)
    with torch.no_grad():
        print("previous", metrics(ref.eval()(raw[held, :lexical].cpu()).softmax(-1),
                                  times[held], marks[held]), flush=True)
    args.output.mkdir()
    for name in args.modes:
        channels, width = MODES[name]
        size = lexical+channels*768
        x = raw[:, :size].cuda()
        a, b, c = x[~held], times[~held].cuda(), x[held]
        models, curves = zip(*(fit(a, b, c, width, seed) for seed in args.seeds))
        scores = []
        for epoch, prob in zip(CHECKS, torch.stack(curves).mean(0), strict=True):
            stats = metrics(prob, times[held], marks[held])
            print(name, epoch, stats, flush=True)
            scores.append(stats[MARKS.index(",")])
        best = scores.index(min(scores))
        config = dict(size=size, width=width, states=[m[best] for m in models],
                      seeds=args.seeds, epoch=CHECKS[best], sentence=args.sentence)
        folder = args.output/name
        folder.mkdir()
        torch.save(dict(base, gaps=config, gap_marks=","), folder/"attention.pt")


def all_marks(output):
    state = torch.load(output/"mark/attention.pt", map_location="cpu", weights_only=True)
    (output/"all").mkdir()
    torch.save(dict(state, gap_marks=MARKS), output/"all/attention.pt")
    base = torch.load(WORK/"breathsB/diction/attention.pt", weights_only=True, map_location="cpu")
    (output/"mix").mkdir()
    torch.save(dict(state, gaps=dict(state["gaps"], prior=base["gaps"])), output/"mix/attention.pt")


def restore_yod(lex, changes):
    """Keep cue distinct from coo. Explicit glides are already correct."""
    for word in ("cue", "cues", "queue", "queues", "queuing", "cute", "cutie"):
        phones = changes.get(word, lex.get(word, ()))
        if phones[:2] == ("k", "ʉː"):
            changes[word] = ("k", "j")+phones[1:]


def select(output):
    from inference.cli import read_lexicon
    state = torch.load(output/"mark/attention.pt", map_location="cpu", weights_only=True)
    restore_yod(read_lexicon(WORK/"hard20/pronunciation.dict"), state["pronunciations"])
    (output/"selected").mkdir()
    torch.save(state, output/"selected/attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    cli.add_argument("--seeds", type=int, nargs="+", default=[423, 424])
    cli.add_argument("--sentence", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    train(data(args.sentence), args)
    if "mark" in args.modes:
        all_marks(args.output)
        select(args.output)
