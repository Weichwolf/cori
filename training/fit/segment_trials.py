#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fit phone duration corrections on intact clauses with text-only phone inputs."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK, load_network, frame_inputs, read_lexicon, extend_uk
from training.corpus.control_data import check
from training.corpus.splits import VALID
from experiments.neural.predicted_clock import passages
from inference.models.vocoder import RATE, STEP


def compact(frames, silence):
    """Recover generated phone features and lengths without any reference times."""
    starts = np.flatnonzero(frames[:, -1] < -1+2/(7*np.exp(frames[:, -2])))
    lengths = np.diff(np.r_[starts, len(frames)])
    keep = frames[starts, 2] != silence
    return np.column_stack([frames[starts[keep], :-2], lengths[keep]]).astype(np.float32)


def match(phones, actual, lengths, vocab):
    """Use phonetic targets only on exactly matched words. Always retain word totals."""
    n = len(phones)
    targets = np.zeros((n, 2), np.float32)
    starts = np.flatnonzero(phones[:, 7])
    for a, b, labels, durations in zip(starts, [*starts[1:], n], actual, lengths, strict=True):
        targets[a, 1] = sum(durations)
        if [vocab.get(p, -1) for p in labels] == phones[a:b, 2].tolist():
            targets[a:b, 0] = durations
    return targets


@torch.inference_mode()
def prepare(state):
    records = json.loads((WORK/"clause-units.json").read_bytes())
    for name in records:
        check(dict(id=name, track=int(name.split("-")[0]), role="inventory"))
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    missing = sorted({w for rows in records.values() for r in rows for w in r[4] if w not in lex})
    if missing:
        extend_uk(lex, missing)
    net = load_network(state)
    annotated = dict(state, stress=True)
    vocab = state["vocab"]
    predictions, parts = [], []
    for name, spans in sorted(records.items()):
        for part in passages(spans):
            text = " ".join(" ".join(row[4])+row[5] for row in part)
            frames = frame_inputs(net, text, lex, annotated)[0].numpy()
            phones = compact(frames, vocab["#"])
            if phones[:, 7].sum() != sum(len(row[4]) for row in part):
                raise ValueError(f"Word count mismatch in {name}")
            predictions.append(phones)
            parts.append((name, part))
    print("frozen", len(parts), "passages", flush=True)
    previous = None
    targets, clauses = [], []
    for (name, part), phones in zip(parts, predictions, strict=True):
        if name != previous:
            with np.load(WORK/"control-all"/(name+".npz")) as row:
                labels, onset, frames = row["labels"], row["onset"], row["idx"]
            length = np.bincount(frames, minlength=len(labels))*RATE/(100*STEP)
            previous = name
        held = int(name.split("-")[0]) in VALID
        actual, durations = [], []
        for _, _, i, j, words, mark, _ in part:
            starts = np.flatnonzero(onset[i:j])+i
            if len(starts) != len(words):
                raise ValueError("Inconsistent word counts")
            for a, b in zip(starts, [*starts[1:], j]):
                keep = labels[a:b] != "#"
                actual.append(labels[a:b][keep])
                durations.append(length[a:b][keep])
            clauses.append((words, mark, held))
        targets.append(match(phones, actual, durations, vocab))
    return clauses, torch.from_numpy(np.concatenate(predictions)), torch.from_numpy(np.concatenate(targets))


def dataset(clauses, x, y):
    from inference.models.reading_semantics import vectors
    words = [(w, m) for w, m, _ in clauses]
    context = torch.cat([vectors(words[i:i+128], "cuda", all_words=True)
                         for i in range(0, len(words), 128)])
    starts = np.r_[np.flatnonzero(x[:, 7].numpy()), len(x)]
    spans = []
    offset = 0
    for tokens, _, held in clauses:
        end = offset+len(tokens)
        spans.append((offset, len(tokens), starts[offset], starts[end]-starts[offset], held))
        offset = end
    if offset != len(context) or offset != len(starts)-1:
        raise ValueError("Inconsistent phone and word counts")
    return torch.tensor(spans), x.cuda(), y.cuda(), context


def batches(spans, held):
    groups = {}
    for offset, size, start, length, valid in spans.tolist():
        if valid == held:
            groups.setdefault(((length+31)//32*32, (size+7)//8*8), []).append((offset, start, length))
    return [(p, w, torch.tensor(g, device="cuda")) for (p, w), g in groups.items()]


def cost(prediction, clock, y, valid, ids, nwords):
    """Word duration error and matched-phone error in mel frames."""
    predicted = clock*prediction.clamp(-.5, .5).exp()*valid
    target = y[..., 0]
    mask = valid & (target > 0)
    index = ids.flatten()
    def pool(values):
        return values.new_zeros(nwords).scatter_add_(0, index, values.flatten())
    word = pool(y[..., 1]*valid)
    diff = pool(predicted)-word
    mse = torch.nn.functional.smooth_l1_loss
    phone_loss = mse(predicted, target, reduction="none", beta=1.5)
    word_loss = mse(diff, torch.zeros_like(diff), reduction="none", beta=3.)
    count = mask.sum()
    words = (word > 0).sum()
    loss = (phone_loss*mask).sum()/count.clamp_min(1)+.35*word_loss.sum()/words.clamp_min(1)
    rounded = predicted.round().clamp(2, 30)*valid
    stats = torch.stack([((rounded-target).abs()*mask).sum(), count,
                         (pool(rounded)-word).abs().sum(), words, rounded.sum(), word.sum()])
    return loss, stats


def run(net, data, block):
    p, w, spans = block
    offset, start, length = spans.unbind(1)
    clock = torch.arange(p, device="cuda")
    valid = clock < length[:, None]
    ids = torch.where(valid, start[:, None]+clock, 0)
    x, y = data[1][ids], data[2][ids]
    index = x[..., 7].long().cumsum(1)-1
    words = torch.where(valid, index+torch.arange(len(spans), device="cuda")[:, None]*w, 0)
    context = data[3][(offset[:, None]+torch.arange(w, device="cuda")).clamp_max(len(data[3])-1)]
    prediction = net(x, valid, context.flatten(0, 1), words)
    return cost(prediction, x[..., -1], y, valid, words, len(spans)*w)


def fit(state, data, output, seed, semantic, stress, width, epochs):
    from inference.models.reading_segments import Segments
    training = batches(data[0], False)
    held = batches(data[0], True)
    args = dict(size=len(state["vocab"])+1, width=width, semantic=semantic, stress=stress)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Segments(**args).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.001, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.0001)
    best = float("inf")
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda.reset_peak_memory_stats()
    start.record()
    for epoch in range(epochs+1):
        if epoch:
            net.train()
            blocks = [(p, w, rows) for p, w, g in training
                      for rows in g[torch.randperm(len(g), device="cuda")].split(256)]
            rng.shuffle(blocks)
            for block in blocks:
                opt.zero_grad()
                loss, _ = run(net, data, block)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step()
            schedule.step()
        if epoch in (0, 1, 2, 4, 8, 12, 16, 24, epochs):
            net.eval()
            with torch.no_grad():
                a, n, b, m, length, ref = torch.stack([run(net, data, block)[1] for block in held]).sum(0)
                phone, word = (torch.stack([a/n, b/m])*1000*STEP/RATE).tolist()
                score = phone+.35*word
                end.record()
                end.synchronize()
                print(output.name, seed, epoch, round(phone, 3), round(word, 3),
                      round(float(length/ref), 4), round(start.elapsed_time(end)/1000, 2),
                      torch.cuda.max_memory_allocated()//2**20, flush=True)
                if score < best:
                    best = score
                    result = dict(epoch=epoch, seed=seed, params=args,
                                  weights={k:v.cpu() for k,v in net.state_dict().items()})
    return result


def train(data, state, output, seeds, epochs, modes):
    for mode in modes:
        folder = output/mode
        folder.mkdir()
        models = [fit(state, data, folder, seed, mode in ("context", "wide"),
                      mode != "plain", 128 if mode == "wide" else 64, epochs) for seed in seeds]
        validation(data, models)
        torch.save(dict(state, segments=models), folder/"attention.pt")


def validation(data, models):
    """Compare rounded ensemble predictions with the unchanged reader."""
    from inference.models.reading_segments import Segments
    nets = []
    for model in models:
        net = Segments(**model["params"]).cuda().eval()
        net.load_state_dict(model["weights"])
        nets.append(net)
    def ensemble(*args):
        return torch.stack([net(*args) for net in nets]).mean(0)
    with torch.no_grad():
        stats = torch.stack([run(ensemble, data, block)[1] for block in batches(data[0], True)]).sum(0)
    a, n, b, m, length, ref = stats
    print("ensemble", int(n), int(m), (torch.stack([a/n, b/m])*1000*STEP/RATE).tolist(),
          float(length/ref), flush=True)


def diction(output):
    state = torch.load(output/"wide/attention.pt", weights_only=True, map_location="cpu")
    changes = dict(state["pronunciations"])
    adjustments = {
        "drew": (("dʒ", "ʉː"), ("d", "ɹ", "ʉː")),
        "envelope": (("ɛ", "m", "v", "ɛ", "l", "ə", "p"), ("ɛ", "m", "v", "ə", "l", "əw", "p")),
    }
    for word, (old, new) in adjustments.items():
        forms = ("", "s") if word == "envelope" else ("",)
        for suffix in forms:
            wordform = word+suffix
            if wordform not in changes or changes[wordform] == old+tuple(suffix):
                changes[wordform] = new+tuple(suffix)
    folder = output/"diction"
    folder.mkdir()
    torch.save(dict(state, pronunciations=changes), folder/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=[362, 363])
    cli.add_argument("--epochs", type=int, default=16)
    cli.add_argument("--modes", nargs="+", choices=["plain", "stress", "context", "wide"],
                     default=["plain", "stress", "context", "wide"])
    args = cli.parse_args()
    args.output.mkdir()
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    train(dataset(*prepare(state)), state, args.output, args.seeds, args.epochs, args.modes)
    if "wide" in args.modes:
        diction(args.output)
