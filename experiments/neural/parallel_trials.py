#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Estimate boundary timing and pitch resets from repeated clause openings."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.parallel_data import panel, WORK
from experiments.neural.cadence_trials import targets, CENTS
from experiments.neural.transition_playback import word_clock, STEP, RATE, paired
from inference.models.reading_parallel import cues, model

SCALE = np.array([150., CENTS, CENTS, CENTS])
STEPS = (0, 5, 15, 40, 100, 200)
SEEDS = range(561, 565)


def gaps(folder, key, record, silence):
    name, part, _, q = record
    frames = np.load(folder/(key+".npy"))
    ids = word_clock(frames)
    generated = np.bincount(ids[(ids >= 0) & (frames[:, 2] == silence)], minlength=len(q))
    a, b, i, j = part[0][0], part[-1][1], part[0][2], part[-1][3]
    with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as data:
        idx = data["idx"][a:b]
        words = data["onset"][i:j].cumsum()[idx-i]-1
        real = np.bincount(words[(words >= 0) & (data["labels"][idx] == "#")], minlength=len(q))
    return 10*real-generated*(1000*STEP/RATE)


def examples(folder, key, record, silence, training):
    _, delta, valid = targets(folder, key, record, silence, training)
    pause = gaps(folder, key, record, silence)
    for i, x in cues(record[2]):
        y = np.array([pause[i-1], delta[i-1, 2], *delta[i, 1:3]])
        mask = np.array([True, valid[i-1, 2], *valid[i, 1:3]])
        yield i, x, y, mask


def collect(folder, silence):
    rows = []
    for key, record in panel(True).items():
        held = hashlib.sha256(record[0].encode()).digest()[0] < 51
        for _, x, y, mask in examples(folder, key, record, silence, True):
            rows.append((held, x, y/SCALE, mask))
    return tuple(torch.from_numpy(np.array(v)).float() for v in zip(*rows))


def errors(d, mask, absolute):
    d = torch.cat([d, d[:, 2:3]-d[:, 1:2]], 1)
    m = torch.cat([mask, mask[:, 1:2]*mask[:, 2:3]], 1)
    loss = d.abs() if absolute else F.smooth_l1_loss(d, torch.zeros_like(d), beta=.5, reduction="none")
    return (loss*m).sum(0)/m.sum(0).clamp(min=1)


def fit(x, y, mask, inner, width, seed, steps, refit=False):
    torch.manual_seed(seed)
    net = model(x.size(1), width).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.012)
    train = ~inner if not refit else torch.ones_like(inner)
    a, b, m = x[train], y[train], mask[train]
    curve = []
    for step in range(steps+1):
        if not refit and step in STEPS:
            with torch.no_grad():
                curve.append(errors(net(x[inner])-y[inner], mask[inner], True))
        if step == steps:
            break
        loss = errors(net(a)-b, m, False).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.cpu().state_dict() if refit else torch.stack(curve)


def trial(folder, dest, state):
    path = folder/"parallel.pt"
    if not path.exists():
        torch.save(collect(folder/"inverted", state["vocab"]["#"]), path)
    held, x, y, mask = [t.cuda() for t in torch.load(path, weights_only=True)]
    inner = held.bool()
    print("fit, inner", int((~inner).sum()), int(inner.sum()), flush=True)
    print("median residual", [round(float(y[~inner & mask[:, i].bool(), i].median())*s, 2)
                              for i, s in enumerate(SCALE)])
    dest.mkdir()
    best = {}
    for size, width in [(7, 16), (x.size(1), 16), (x.size(1), 64)]:
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        data = x[:, :size]
        scores = torch.stack([fit(data, y, mask, inner, width, seed, STEPS[-1]) for seed in SEEDS])
        print(size, width, "seconds", round(time.perf_counter()-start, 2),
              "MiB", round(torch.cuda.max_memory_allocated()/2**20, 1))
        for name, curve in [("pause", scores[:, :, 0]), ("pitch", scores[:, :, 1:].mean(-1))]:
            avg = curve.mean(0)
            idx = int(avg.argmin())
            print(name, avg.cpu().numpy().round(4), "seed deltas",
                  (curve[:, idx]-curve[:, 0]).cpu().numpy().round(4), flush=True)
            value = float(avg[idx])
            if idx and (name not in best or value < best[name][0]):
                best[name] = (value, size, width, STEPS[idx])
    for name, (_, size, width, steps) in best.items():
        print("refit", name, size, width, steps)
        states = [fit(x[:, :size], y, mask, inner, width, seed, steps, True) for seed in SEEDS]
        cfg = dict(size=size, width=width, states=states, pitch=name=="pitch", pause=name=="pause")
        (dest/name).mkdir()
        torch.save(dict(state, parallel=cfg), dest/name/"attention.pt")


def score(folder, models, silence):
    data = panel(False)
    for key in data:
        for name in models:
            for ext in (".npy", ".wav"):
                if not (folder/name/(key+ext)).is_file():
                    raise ValueError("Incomplete frozen readings")
    rows = []
    for key, record in data.items():
        by_model = [examples(folder/name, key, record, silence, False) for name in models]
        for group in zip(*by_model, strict=True):
            i = group[0][0]
            m = np.logical_and.reduce([r[3] for r in group])
            row = dict(key=key, word=i, pause={}, jump={}, pitch={})
            for name, (_, _, y, _) in zip(models, group, strict=True):
                row["pause"][name] = float(y[0])
                if m[1] and m[2]:
                    row["jump"][name] = float(y[2]-y[1])
                if m[1:].any():
                    row["pitch"][name] = float(abs(y[1:][m[1:]]).mean())
            rows.append(row)
    (folder/"results.json").write_text(json.dumps(rows, indent=2))
    for field in ("pause", "jump", "pitch"):
        sub = [r for r in rows if r[field]]
        print(field, len(sub), np.mean([np.abs(list(r[field].values())) for r in sub], 0).round(2))
        for name in models[1:]:
            print(name, paired(sub, field, models[0], name))
            ordered = sorted(sub, key=lambda r: abs(r[field][name])-abs(r[field][models[0]]))
            for r in (ordered[0], ordered[-1]):
                print(r["key"], r["word"], r[field])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", type=Path)
    mode.add_argument("--score", nargs="+")
    args = cli.parse_args()
    torch.set_num_threads(1)
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    if args.train:
        trial(args.folder, args.train, state)
    else:
        score(args.folder, args.score, state["vocab"]["#"])
