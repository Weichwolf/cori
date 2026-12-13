#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Train and evaluate multiple internal pause predictions on intact clauses."""

import argparse
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.fit.semantic_trials import WORK, collect
from inference.models.reading_boundaries import LEVELS
from inference.models.reading_breaths import Breath, select


def indices(groups):
    _, lengths = torch.unique_consecutive(groups, return_counts=True)
    start = lengths.cumsum(0)-lengths
    offsets = torch.arange(int(lengths.max()))
    return torch.where(offsets < lengths[:, None], start[:, None]+offsets, -1)


def neighbors(gaps, valid):
    """Whether there is another pause up to four words to the left or right."""
    pauses = (gaps >= 120) & valid
    windows = F.pad(pauses, (4, 4)).unfold(1, 9, 1)
    return torch.stack([windows[..., :4].any(-1), windows[..., 5:].any(-1)], -1).float()


def loss(z, y, valid, auxiliary, emphasis=0.):
    gap = y[..., 0]
    hz = y[..., 1:3]
    targets = (gap[..., None] >= y.new_tensor(LEVELS)).float()
    bce = F.binary_cross_entropy_with_logits
    errors = bce(z[..., :7], targets, reduction="none").mean(-1)
    pitch = (hz.clamp_min(1)/194).log()*5
    errors += .05*((z[..., 7:9]-pitch).abs()*(hz > 0)).mean(-1)
    if auxiliary:
        errors += .25*bce(z[..., 9:11], neighbors(gap, valid), reduction="none").mean(-1)
    if emphasis:
        pace = F.smooth_l1_loss(z[..., 11:15], y[..., 3:7], beta=.3, reduction="none")
        errors += emphasis*pace.mean(-1)
    return (errors*valid).sum()/valid.sum().clamp_min(1)


def fit(data, seed, width, depth, auxiliary, epochs, emphasis=0.):
    x, y, groups, held = data
    torch.manual_seed(seed)
    net = Breath(x.size(1), width, depth, 4 if emphasis else 0).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.002, fused=True)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda.reset_peak_memory_stats()
    start.record()
    ids = indices(groups)
    test = ids[held[ids[:, 0]]].cuda()
    train = ids[~held[ids[:, 0]]]
    sizes = (train >= 0).sum(1)
    buckets = [train[(sizes > i-4) & (sizes <= i), :i].cuda()
               for i in range(4, train.size(1)+4, 4)]
    states, scores = [], []
    for epoch in range(1, epochs+1):
        blocks = [block for b in buckets if len(b)
                  for block in b[torch.randperm(len(b), device="cuda")].split(256)]
        net.train()
        for k in torch.randperm(len(blocks)).tolist():
            batch = blocks[k]
            valid = batch >= 0
            z = net(x[batch], valid)
            value = loss(z, y[batch].masked_fill(~valid[..., None], 0), valid, auxiliary, emphasis)
            opt.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        if epoch in (2, 4, 6, 8, 12, epochs):
            with torch.no_grad():
                valid = test >= 0
                z = net.eval()(x[test], valid)
                scores.append(z[valid][:, :7].sigmoid().cpu())
                states.append((epoch, {k:v.cpu() for k, v in net.state_dict().items()}))
    end.record()
    end.synchronize()
    print("fit", seed, round(start.elapsed_time(end)/1000, 2),
          torch.cuda.max_memory_allocated()//2**20, flush=True)
    return states, torch.stack(scores)


def metrics(scores, gaps, groups, threshold=.5, spacing=5):
    truth = gaps >= 120
    ranked = truth[scores[:, 2].argsort(descending=True)]
    ap = (ranked.cumsum(0)/torch.arange(1, len(ranked)+1))[ranked].mean()
    lengths = torch.unique_consecutive(groups, return_counts=True)[1]
    predicted = torch.zeros_like(gaps)
    offset = 0
    for block in scores.split(lengths.tolist()):
        for i, ms in select(block, threshold, spacing).items():
            predicted[offset+i] = ms
        offset += len(block)
    chosen = predicted > 0
    long = torch.repeat_interleave(lengths >= 17, lengths)
    return (round(float(ap), 4), int(chosen.sum()), int((chosen & truth).sum()),
            int((chosen & (gaps <= 35)).sum()), int((chosen & truth & long).sum()),
            round(float((predicted-gaps).abs().mean()), 4))


MODES = {"single": (96, 0, False), "near": (96, 2, False), "joint": (96, 2, True),
         "wide": (192, 3, True)}


def train(raw, args):
    features, embeddings, y, groups, held = raw
    x = torch.cat((features, .25*embeddings), 1).cuda()
    data = x, y.cuda(), groups, held
    state = torch.load(WORK/"arcs2/expressive/attention.pt", weights_only=True, map_location="cpu")
    args.output.mkdir()
    for name in args.modes:
        print(name, flush=True)
        width, depth, auxiliary = MODES[name]
        states, scores = zip(*(fit(data, seed, width, depth, auxiliary, args.epochs)
                               for seed in args.seeds))
        for j, mean in enumerate(torch.stack(scores).mean(0)):
            epoch = states[0][j][0]
            print(name, epoch, *(metrics(mean, y[held, 0], groups[held], t) for t in (.4, .5, .6)),
                  flush=True)
            bundle = dict(semantic=True, levels=LEVELS, width=width, depth=depth,
                          states=[s[j][1] for s in states], seeds=args.seeds, threshold=.5, spacing=5)
            folder = args.output/f"{name}{epoch}"
            folder.mkdir()
            torch.save(dict(state, boundaries=bundle), folder/"attention.pt")


@torch.inference_mode()
def combine(raw, output):
    """Test whether averaging with Joint 8 preserves useful baseline pauses."""
    from inference.models.reading_semantics import estimate
    features, embeddings, y, groups, held = raw
    x = torch.cat([features[held], .25*embeddings[held]], 1)
    lengths = torch.unique_consecutive(groups[held], return_counts=True)[1].tolist()
    prior = torch.load(WORK/"arcs2/expressive/attention.pt", weights_only=True, map_location="cpu")["boundaries"]
    state = torch.load(output/"wide4/attention.pt", weights_only=True, map_location="cpu")
    blend = dict(state["boundaries"], prior=prior)
    for name, bundle in (("original", prior), ("blend", blend)):
        p = estimate(x, lengths, bundle)
        for spacing in (100, 5, 6):
            print(name, spacing, *(metrics(p, y[held, 0], groups[held], t, spacing) for t in (.4, .5, .6)))
    (output/"blend").mkdir()
    torch.save(dict(state, boundaries=blend), output/"blend/attention.pt")


def verb_forms(phones):
    """Use the stem of a consistent sibling entry for audited dictionary errors."""
    changes = {}
    for word in ("apply", "supply", "intensify", "multiply"):
        past = phones.get(word[:-1]+"ied", ())
        if phones.get(word, ())[-1:] == ("i",) and past[-2:] == ("aj", "d"):
            changes[word] = past[:-1]
    for base, form, suffix in (("rely", "relied", ("d",)), ("spy", "spied", ("d",)),
                               ("deny", "denying", ("ɪ", "ŋ"))):
        stem = phones.get(base, ())
        if base == "rely" and phones.get("relies", ())[-2:] == ("aj", "z"):
            stem = phones["relies"][:-1]
        old = phones.get(form, ())
        ending = old[-len(suffix)-1:]
        if stem[-1:] == ("aj",) and ending in (("i",)+suffix, ("iː",)+suffix):
            changes[form] = stem+suffix
    return changes


def diction(output):
    from inference.cli import read_lexicon
    state = torch.load(output/"blend/attention.pt", weights_only=True, map_location="cpu")
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    state["boundaries"]["spacing"] = 6
    state["pronunciations"].update(verb_forms(lex | state["pronunciations"]))
    (output/"diction").mkdir()
    torch.save(state, output/"diction/attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=[417, 418])
    cli.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    cli.add_argument("--epochs", type=int, default=12)
    args = cli.parse_args()
    torch.set_num_threads(1)
    data = collect(WORK)
    train(data, args)
    if "wide" in args.modes and args.epochs >= 4:
        combine(data, args.output)
        diction(args.output)
