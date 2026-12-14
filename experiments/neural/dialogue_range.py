# SPDX-License-Identifier: GPL-3.0-only
"""Assess whether sentence pitch span is predictable on the frozen reader clock."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from experiments.neural.paragraph_playback import records
from experiments.neural.spectral_clock import digest
from experiments.neural.word_label_trials import CENTS, WORK, corpus
from inference.models.reading_dialogue import quoted
from inference.models.reading_word_accent import WordAccent
from training.corpus.splits import VALID


def flags():
    original = WORK/"dash-joins"
    result = {}
    for single in (True, False):
        for name, group, _, q in records(original, training=True, singles=single, transitions=not single):
            i = 0
            for unit in group:
                n = len(unit[4])
                result[name, unit[2]] = q[i:i+n].tolist()
                i += n
    for book in ("secret-agent-v2", "seacole"):
        root = WORK/"catalog-92/sources"/book/"inventory"
        for name, group, text, _ in corpus(root, root/"clips.json", 1):
            q, _ = quoted(text)
            i = 0
            for unit in group:
                n = len(unit[4])
                result[name, unit[2]] = q[i:i+n]
                i += n
    return result


def summary(values):
    low, high = torch.quantile(values, values.new_tensor([.1, .9]))
    return high-low


@torch.inference_mode()
def prepare(parent, cache, output):
    torch.set_num_threads(1)
    controls, labels = [torch.load(cache/f"{name}.pt", weights_only=True, map_location="cpu")
                        for name in ("controls", "labels")]
    if controls["parent"] != labels["parent"] or controls["parent"] != digest(parent):
        raise ValueError("Stale parent")
    cfg = torch.load(parent, weights_only=True, map_location="cpu")["word_accents"]
    if cfg.get("contour") or cfg.get("information"):
        raise ValueError("Expected scalar word accents")
    masks = flags()
    data = []
    for (_, name, units, held, x, base), (inner, book, rows, clock, target) in zip(
            controls["rows"], labels["rows"], strict=True):
        track = int(name.partition("-")[0])
        if book != track//100 or held != inner or held != (track in VALID if track < 400 else track%5 == 3):
            raise ValueError("Chapter mismatch")
        if not torch.equal(rows, x) or not torch.equal(clock, base):
            raise ValueError("Inconsistent controls")
        if held:
            continue
        q = [v for u in units for v in masks[name, u[2]]]
        if len(q) != len(x):
            raise ValueError("Missing quote flags")
        marks = [u[5] for u in units]
        features = [len(q)/20, len(units)/4, np.mean(q), q[0], q[-1], any(q) and not all(q),
                    "?" in marks, "!" in marks, "," in marks]
        data.append((track, torch.tensor(features).float(), x.float(), base, target))
    model = WordAccent().cuda().eval()
    result = []
    for start in range(0, len(data), 128):
        batch = data[start:start+128]
        x = nn.utils.rnn.pad_sequence([r[2] for r in batch], batch_first=True).cuda()
        valid = torch.arange(x.shape[1], device="cuda") < x.new_tensor([len(r[2]) for r in batch])[:, None]
        offsets = []
        for weights in cfg["states"]:
            model.load_state_dict(weights)
            offsets.append(model(x, valid))
        offset = torch.stack(offsets).mean(0).cpu()
        for i, (track, structure, row, base, target) in enumerate(batch):
            pitch = base[:, 1:3]+offset[i, :len(row), None]
            voice = base[:, 3:] >= 2
            mask = voice & (target[..., 1] >= 2)
            if mask.sum() < 8:
                continue
            center = pitch[voice].mean()
            span = summary(pitch[voice])
            features = torch.cat((structure, center[None], span[None], row.mean(0)))
            result.append((track, features, pitch[mask]-center, target[..., 0][mask]-center,
                           target[..., 2][mask] > 0))
    print(len(result), "usable inventory sentences", flush=True)
    torch.save(result, output)


def pack(rows):
    tracks, features, pitch, target, checked = zip(*rows, strict=True)
    ranges = torch.stack([torch.stack([summary(p), summary(y)]) for p, y in zip(pitch, target)])
    mask = torch.arange(max(map(len, pitch))) < torch.tensor(list(map(len, pitch)))[:, None]
    padded = [nn.utils.rnn.pad_sequence(v, batch_first=True) for v in (pitch, target, checked)]
    return [a.cuda() for a in (torch.tensor(tracks), torch.stack(features), ranges, mask, *padded)]


def errors(scale, ranges, mask, pitch, target, checked, *, register=False):
    if register:
        shift = pitch-target+(scale[:, None]-1)*mask
        scale = torch.ones_like(scale)
    else:
        shift = scale[:, None]*pitch-target
    reliable = checked & mask
    return torch.stack(((ranges[:, 0]*scale-ranges[:, 1]).abs(),
                        shift.abs().sum(1)/mask.sum(1),
                        (shift.abs()*reliable).sum(1)/reliable.sum(1).clamp_min(1)), 1)*CENTS


def report(label, scale, data, *, register=False):
    tracks, x, ranges, mask, pitch, target, checked = data
    metrics = errors(scale, *data[2:], register=register)
    for name, group in (("all", tracks >= 0), ("plain", x[:, 2] == 0),
                        ("mixed", x[:, 5] > 0), ("quoted", x[:, 2] == 1),
                        ("quoted?!", (x[:, 2] == 1) & (x[:, 6:8].sum(1) > 0))):
        values = metrics[group].mean(0)
        values[2] = metrics[group & checked.any(1), 2].mean()
        value = (scale[group]-1)*CENTS if register else scale[group]
        print(label, name, int(group.sum()), len(tracks[group].unique()), round(float(value.mean()), 3),
              (ranges[group].median(0).values*CENTS).cpu().numpy().round(), values.cpu().numpy().round(2))


def fit(path):
    torch.set_num_threads(1)
    rows = torch.load(path, weights_only=True)
    folds = [[r for r in rows if (r[0]%5 == k if k else r[0]%5 not in (2, 3))] for k in (0, 3, 2)]
    train, dev, test = map(pack, folds)
    for name, data in zip(("train", "dev", "test"), (train, dev, test)):
        report(name, torch.ones_like(data[1][:, 0]), data)
    report("train-oracle", (train[2][:, 1]/train[2][:, 0].clamp_min(.01)).clamp(.65, 1.55), train)
    difference = (train[5]-train[4]).masked_fill(~train[3], float("nan"))
    offset = difference.nanmedian(1).values.clamp(-.8, .8)
    report("register-oracle", 1+offset, train, register=True)
    # Minimize mean sentence MAE with a single shared offset on the fitting fold.
    weights = train[3]/train[3].sum(1, keepdim=True)
    values, indices = difference[train[3]].sort()
    mass = weights[train[3]][indices].cumsum(0)
    constant = values[torch.searchsorted(mass, mass[-1]/2)].clamp(-.8, .8)
    fixed = torch.ones_like(test[1][:, 0])+constant
    report("fixed", fixed, test, register=True)
    for size, width in ((11, 24), (train[1].shape[1], 64)):
        for weight in (0., 2., None):
            register = weight is None
            predictions = []
            for seed in (1101, 1102, 1103):
                torch.manual_seed(seed)
                model = nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Dropout(.25),
                                      nn.Linear(width, 1), nn.Tanh()).cuda()
                nn.init.zeros_(model[-2].weight)
                nn.init.zeros_(model[-2].bias)
                opt = torch.optim.AdamW(model.parameters(), lr=.002)
                rng = torch.Generator(device="cuda").manual_seed(seed)

                def predict(x):
                    return 1+(.8 if register else .5)*model(x[:, :size]).flatten()

                best, curve = float("inf"), []
                start = time.monotonic()
                for step in range(1, 501):
                    model.train()
                    ids = torch.randint(len(train[0]), (128,), generator=rng, device="cuda")
                    metrics = errors(predict(train[1][ids]), *(v[ids] for v in train[2:]), register=register)
                    cost = metrics[:, 1] if register else metrics[:, 0]+weight*metrics[:, 1]
                    loss = cost.mean()/CENTS
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    if step in (25, 75, 150, 300, 500):
                        model.eval()
                        with torch.no_grad():
                            span, mae, _ = errors(predict(dev[1]), *dev[2:], register=register).mean(0).tolist()
                            score = mae if register else span+weight*mae
                            curve.append(round(score, 2))
                            if score < best:
                                best = score
                                choice = step
                                state = {k: v.clone() for k, v in model.state_dict().items()}
                model.load_state_dict(state)
                with torch.no_grad():
                    predictions.append(predict(test[1]))
                print(size, weight, seed, curve, choice, round(time.monotonic()-start, 2), flush=True)
            estimate = torch.stack(predictions).mean(0)
            report(f"{size}-{weight}", estimate, test, register=register)
            if register:
                delta = (errors(estimate, *test[2:], register=True)-errors(fixed, *test[2:], register=True))[:, 1]
                changes = np.array([float(delta[test[0] == track].mean()) for track in test[0].unique()])
                draws = np.random.default_rng(1101).choice(changes, size=(10000, len(changes)))
                print("chapter delta vs fixed", changes.mean(), np.quantile(draws.mean(1), [.025, .975]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("local/word-pitch-contours"))
    args = parser.parse_args()
    if args.parent:
        prepare(args.parent, args.cache, args.output)
    fit(args.output)
