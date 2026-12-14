# SPDX-License-Identifier: GPL-3.0-only
"""Learn word pitch location and movement on the current reader's text-only clock."""

import argparse
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.neural.word_label_trials import CENTS, checked_pitch, corpus
from inference.cli import WORK, extend_uk, frame_inputs, load_network, read_lexicon
from inference.models.reading_prominence import WIDTH, voiced_rank
from inference.models.reading_shape import membership
from inference.models.reading_word_accent import WordAccent, word_inputs

MODES = ("scalar", "contour", "contour-expanded")
SEEDS = (901, 902)


@torch.inference_mode()
def freeze(model, output, secret, seacole):
    raw = model.read_bytes()
    parent = torch.load(model, weights_only=True, map_location="cpu")
    parent.pop("word_accents", None)
    net = load_network(parent).cuda()
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    specs = (
        (WORK/"dash-joins", WORK/"dash-joins/four-books/clips.json", 3, 0, 400),
        (secret, secret/"clips.json", 1, 501, 511),
        (seacole, seacole/"clips.json", 1, 701, 715),
    )
    all_rows = []
    for root, manifest, stride, first, stop in specs:
        rows = list(corpus(root, manifest, stride))
        missing = sorted({w for _, units, _, _ in rows for unit in units for w in unit[4] if w not in lex})
        extend_uk(lex, missing)
        for index, (name, units, text, held) in enumerate(rows):
            track = int(name.partition("-")[0])
            if not first <= track < stop:
                raise ValueError(f"Unexpected source track in {manifest}: {name}")
            if first:
                held = track % 5 == 3
            frames = frame_inputs(net, text, lex, parent, streaming=True)[0].numpy()
            x, base, _, lengths, _ = word_inputs(net, frames, text, parent["vocab"]["#"])
            if lengths != [len(x)]:
                raise ValueError(f"Expected one complete unit in {name}")
            all_rows.append((str(root), name, units, held, x.half().cpu(), base.cpu()))
            if index % 500 == 0:
                print(root.name, "frozen from text", index, "/", len(rows), flush=True)
        print(root.name, "frozen", len(rows), "units", flush=True)
    torch.save(dict(parent=sha256(raw).hexdigest(), rows=all_rows), output)


def half_targets(source, units, length, checked):
    start, end = units[0][0], units[-1][1]
    first, last = units[0][2], units[-1][3]
    idx = source["idx"][start:end]
    f0 = source["f0"][start:end]
    words = source["onset"][first:last].cumsum()[idx-first]-1
    if len(words) == 0 or words[-1]+1 != length:
        raise ValueError("Pitch labels do not match the frozen text")
    voiced = (words >= 0) & (f0 > 0) & (source["labels"][idx] != "#")
    ids = words[voiced]
    halves = ids*2+(voiced_rank(ids) >= .5)
    size = length*2
    count = np.bincount(halves, minlength=size)
    pitch = np.bincount(halves, weights=5*np.log(f0[voiced]/194), minlength=size)
    reliable = np.bincount(halves, weights=checked[start:end][voiced], minlength=size)
    return torch.tensor(np.stack((pitch/count.clip(min=1), count, reliable/count.clip(min=1)), -1)
                        .reshape(length, 2, 3), dtype=torch.float32)


def label(cache, filename):
    data = torch.load(cache, weights_only=True, map_location="cpu")
    rows = []
    for (root, name), group in groupby(data["rows"], key=lambda row: row[:2]):
        with np.load(Path(root)/"control-all"/f"{name}.npz") as source:
            source = {k: source[k] for k in ("onset", "labels", "idx", "x", "f0")}
            checked = checked_pitch(source["f0"], source["x"], source["idx"], source["labels"])
            for _, _, units, held, x, base in group:
                rows.append((held, int(name.partition("-")[0])//100, x, base,
                             half_targets(source, units, len(x), checked)))
    torch.save(dict(parent=data["parent"], rows=rows), filename)


def padded(rows):
    x, base, y = (torch.nn.utils.rnn.pad_sequence(items, batch_first=True).cuda()
                  for items in zip(*(r[2:] for r in rows), strict=True))
    book = torch.tensor([r[1] for r in rows], device=x.device)
    return x, base, y, book


def losses(x, base, y, delta):
    pitch, count, agreement = y.unbind(-1)
    valid = base[..., 0] > 0
    eligible = (base[..., 3:5] >= 2) & (count >= 2)
    actual = base[..., 1:3]+(delta[..., None] if delta.ndim == 2 else delta)
    weight = (.5+.5*agreement)*eligible
    error = actual-pitch
    wing = error[..., 1]-error[..., 0]
    both = eligible.all(-1)
    word_error = (error*eligible).sum(-1)/eligible.sum(-1).clamp_min(1)
    pairs = (eligible.any(-1)[:, :, None] & eligible.any(-1)[:, None, :]
             & membership(x[..., WIDTH-5], valid))
    nearby = torch.ones(pairs.shape[-2:], device=x.device, dtype=torch.bool).triu(1).tril(4)
    intervals = word_error[:, None, :]-word_error[:, :, None]
    def mean(values, support):
        return (values*support).sum()/support.sum().clamp_min(1)
    def smooth(value):
        return F.smooth_l1_loss(value, torch.zeros_like(value), beta=.4, reduction="none")
    objective = mean(smooth(error), weight)+.20*mean(smooth(wing), weight.min(-1).values)
    objective = objective+.25*mean(smooth(intervals), pairs & nearby)
    values = torch.stack(((error.abs()*eligible).sum(), (wing.abs()*both).sum(),
                          eligible.sum(), both.sum()))
    return objective, values


@torch.inference_mode()
def measure(models, held):
    stats = []
    for x, base, y, _ in held:
        x = x.float()
        if models:
            delta = torch.stack([m(x, base[..., 0] > 0) for m in models]).mean(0)
        else:
            delta = torch.zeros_like(base[..., 0])
        stats.append(losses(x, base, y, delta)[1])
    sums = torch.stack(stats).sum(0)
    return (sums[:2]*CENTS/sums[2:].clamp_min(1)).tolist()


def fit(model_path, cache, output, steps):
    raw = model_path.read_bytes()
    state = torch.load(model_path, weights_only=True, map_location="cpu")
    data = torch.load(cache, weights_only=True, map_location="cpu")
    if data["parent"] != sha256(raw).hexdigest():
        raise ValueError("Pitch labels belong to a different text reader")
    held_rows = [r for r in data["rows"] if r[0]]
    held = [padded(held_rows[i:i+128]) for i in range(0, len(held_rows), 128)]
    training = [r for r in data["rows"] if not r[0]]
    x, base, y, books = padded(training)
    counts = torch.bincount(books)
    baseline = measure([], held)
    old = []
    for weights in state.get("word_accents", {}).get("states", ()):
        head = WordAccent().cuda().eval()
        head.load_state_dict(weights)
        old.append(head)
    report = dict(parent=measure(old, held), uncorrected=baseline, counts=counts.tolist(),
                  held_counts=torch.bincount(torch.tensor([r[1] for r in held_rows])).tolist(), fits={})
    print("reference", report, flush=True)
    output.mkdir()
    for mode in MODES:
        weights = counts[books].float().rsqrt()
        if mode != "contour-expanded":
            weights = weights*(books != 7)
        ensemble, runs = [], {}
        for seed in SEEDS:
            torch.manual_seed(seed)
            head = WordAccent(contour=mode != "scalar").cuda()
            opt = torch.optim.AdamW(head.parameters(), lr=.00055, fused=True)
            sampler = torch.Generator(device="cuda").manual_seed(seed+1000)
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            curve, best = {}, float("inf")
            for step in range(1, steps+1):
                head.train()
                ids = torch.multinomial(weights, 64, replacement=True, generator=sampler)
                bx, bb, by = x[ids].float(), base[ids], y[ids]
                opt.zero_grad(set_to_none=True)
                error, _ = losses(bx, bb, by, head(bx, bb[..., 0] > 0))
                error.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
                opt.step()
                if step not in (min(100, steps), min(350, steps), steps):
                    continue
                values = measure([head.eval()], held)
                curve[step] = values
                quality = values[0]+.25*values[1]
                if quality < best:
                    best, selected = quality, step
                    chosen = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                print(mode, seed, step, [round(v, 2) for v in values], flush=True)
            head.load_state_dict(chosen)
            ensemble.append(head.eval())
            runs[seed] = dict(step=selected, curve=curve, seconds=time.monotonic()-start,
                              peak_mib=torch.cuda.max_memory_allocated()//2**20)
        config = dict(states=[{k: v.cpu() for k, v in h.state_dict().items()} for h in ensemble],
                      contour=mode != "scalar", seeds=list(SEEDS))
        torch.save(dict(state, word_accents=config), output/f"{mode}.pt")
        report["fits"][mode] = dict(runs=runs, metrics=measure(ensemble, held))
    (output/"results.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    make = sub.add_parser("freeze")
    make.add_argument("model", type=Path)
    make.add_argument("output", type=Path)
    make.add_argument("--secret", type=Path, required=True)
    make.add_argument("--seacole", type=Path, required=True)
    attach = sub.add_parser("labels")
    attach.add_argument("cache", type=Path)
    attach.add_argument("output", type=Path)
    train = sub.add_parser("fit")
    train.add_argument("model", type=Path)
    train.add_argument("cache", type=Path)
    train.add_argument("output", type=Path)
    train.add_argument("--steps", type=int, default=700)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.command == "freeze":
        freeze(args.model, args.output, args.secret, args.seacole)
    elif args.command == "labels":
        label(args.cache, args.output)
    else:
        if args.steps < 1:
            cli.error("Expected a positive step count")
        fit(args.model, args.cache, args.output, args.steps)
