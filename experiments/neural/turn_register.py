# SPDX-License-Identifier: GPL-3.0-only
"""Learn local pitch changes where narration and direct speech alternate."""

import argparse
from itertools import groupby
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from experiments.neural.dialogue_range import flags
from experiments.neural.dialogue_scripts import insert
from experiments.neural.word_label_trials import CENTS, corpus, checked_pitch
from experiments.neural.word_pitch_contours import half_targets
from inference.cli import WORK, extend_uk, frame_inputs, load_network, read_lexicon
from inference.models.reading_word_accent import word_inputs, WordAccent


def mixed():
    masks = flags()
    sources = WORK/"catalog-92/sources"
    original = WORK/"dash-joins"
    for root in (original, sources/"secret-agent-v2/inventory", sources/"seacole/inventory"):
        manifest = root/"four-books/clips.json" if root == original else root/"clips.json"
        for name, units, _, held in corpus(root, manifest, 1):
            track = int(name.partition("-")[0])
            if not (0 <= track < 400 or 501 <= track < 511 or 701 <= track < 715):
                raise ValueError("Unexpected chapter in inventory")
            if held or (track >= 400 and track%5 == 3):
                continue
            q = [v for unit in units for v in masks[name, unit[2]]]
            if any(q) and not all(q):
                plain = " ".join(" ".join(u[4])+u[5] for u in units)
                yield str(root), name, units, insert(plain, q), q


@torch.inference_mode()
def freeze(parent, output, *, examples=None):
    torch.set_num_threads(1)
    state = torch.load(parent, weights_only=True, map_location="cpu")
    config = state.pop("word_accents")
    if any(config.get(k) for k in ("opening", "timing", "information", "contour", "turn_register")):
        raise ValueError("Expected the unmodified scalar accent parent")
    net = load_network(state).cuda().eval()
    models = []
    for weights in config["states"]:
        model = WordAccent().cuda().eval()
        model.load_state_dict(weights)
        models.append(model)
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    rows = list(mixed() if examples is None else examples)
    print(len(rows), "mixed units", flush=True)
    extend_uk(lex, sorted({w for _, _, units, _, _ in rows for u in units for w in u[4] if w not in lex}))
    result = []
    for index, (root, name, units, text, q) in enumerate(rows):
        frames = frame_inputs(net, text, lex, state, streaming=True)[0].numpy()
        x, base, _, lengths, _ = word_inputs(net, frames, text, state["vocab"]["#"])
        if lengths != [len(q)]:
            raise ValueError("Inconsistent text and pitch clock")
        valid = torch.ones((1, len(q)), dtype=torch.bool, device=x.device)
        offset = torch.stack([model(x[None], valid)[0] for model in models]).mean(0)
        result.append((root, name, units, q, x.cpu(), base.cpu(), offset.cpu()))
        if index%100 == 0:
            print(index, name, flush=True)
    torch.save(result, output)


def label(cache, output):
    rows = torch.load(cache, weights_only=True)
    result = []
    for (root, name), group in groupby(rows, key=lambda row: row[:2]):
        with np.load(Path(root)/"control-all"/f"{name}.npz") as source:
            data = {k: source[k] for k in ("onset", "labels", "idx", "x", "f0")}
        checked = checked_pitch(data["f0"], data["x"], data["idx"], data["labels"])
        for _, _, units, q, x, base, offset in group:
            y = half_targets(data, units, len(q), checked)
            result.append((int(name.partition("-")[0]), q, x, base, offset, y))
    torch.save(result, output)


def pack(rows, *, attributed=False):
    from inference.models.reading_turn_register import attribution, features

    xs, residuals, pairs, tracks = [], [], [], []
    for track, q, x, base, offset, target, *extra in rows:
        parts, lengths = features(x, base, offset, q)
        if attributed:
            parts = attribution(parts, lengths, extra[0], q[0])
        valid = (base[:, 3:] >= 2) & (target[..., 1] >= 2)
        delta = target[..., 0]-base[:, 1:3]-offset[:, None]
        previous = None
        for part, mask, values in zip(parts, valid.split(lengths), delta.split(lengths), strict=True):
            if mask.sum() < 2:
                previous = None
                continue
            if previous is not None:
                pairs.append((previous, len(xs)))
            previous = len(xs)
            xs.append(part)
            residuals.append(values[mask])
            tracks.append(track)
    targets = nn.utils.rnn.pad_sequence(residuals, batch_first=True)
    mask = torch.arange(targets.shape[1]) < torch.tensor(list(map(len, residuals)))[:, None]
    print(len(rows), "units", len(set(tracks)), "chapters", len(xs), "turns", len(pairs), "edges")
    return tuple(t.cuda() for t in (torch.stack(xs), targets, mask, torch.tensor(pairs)))


def errors(offset, targets, mask, pairs):
    diff = offset[:, None]-targets
    point = (diff.abs()*mask).sum(1)/mask.sum(1)
    mean = (diff*mask).sum(1)/mask.sum(1)
    left, right = pairs.T
    return torch.stack((point.mean(), (mean[left]-mean[right]).abs().mean()))*CENTS


def attributed_rows(rows, controls):
    source = torch.load(controls, weights_only=True)
    result = []
    for row, (_, name, units, flags, x, base, offset) in zip(rows, source, strict=True):
        track, q, features, clock, shift, _ = row
        if (track != int(name.partition("-")[0]) or flags != q or not torch.equal(x, features)
                or not torch.equal(base, clock) or not torch.equal(offset, shift)):
            raise ValueError("Mismatched turn cues")
        result.append((*row, [w for unit in units for w in unit[4]]))
    return result


def fit(parent, cache, output, *, controls=None):
    from inference.models.reading_turn_register import CUES

    torch.set_num_threads(1)
    rows = torch.load(cache, weights_only=True)
    if controls is not None:
        rows = attributed_rows(rows, controls)
    train, dev, test = [pack([r for r in rows if (r[0]%5 == k if k else r[0]%5 not in (2, 3))],
                             attributed=controls is not None)
                        for k in (0, 3, 2)]
    modes = (("role", 7, 16), ("context", train[0].shape[1], 48))
    if controls is not None:
        modes = (("role", 7, 16), ("cue", 7+2*len(CUES), 16), ("report", train[0].shape[1], 48))
    fit_packed(parent, output, train, dev, test, modes)


def fit_packed(parent, output, train, dev, test, modes):
    from inference.models.reading_turn_register import network

    for label, data in zip(("train", "dev", "check"), (train, dev, test)):
        print(label, errors(torch.zeros_like(data[0][:, 0]), *data[1:]).tolist())
    for role in (0, 1):
        keep = train[0][:, 0] == role
        print("role", role, "residual cents", (train[1][keep][train[2][keep]].median()*CENTS).item())
    state = torch.load(parent, weights_only=True, map_location="cpu")
    output.mkdir(exist_ok=True)
    for name, size, width in modes:
        states, predictions = [], []
        for seed in (1111, 1112, 1113):
            torch.manual_seed(seed)
            net = network(size, width).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=.003)
            start = time.monotonic()
            curve = []
            best = float("inf")
            # Trace later cue validation costs without changing the preselected screen.
            steps = (10, 25, 50, 100, 200, 400)
            if name == "cue":
                steps += (600, 800, 1200, 1600)
            for step in range(1, steps[-1]+1):
                net.train()
                shift = .8*net(train[0][:, :size]).flatten()
                point, edge = errors(shift, *train[1:])
                loss = (point+.5*edge)/CENTS
                opt.zero_grad()
                loss.backward()
                opt.step()
                if step in steps:
                    net.eval()
                    with torch.no_grad():
                        shift = .8*net(dev[0][:, :size]).flatten()
                        point, edge = errors(shift, *dev[1:]).tolist()
                        score = point+.5*edge
                        curve.append(round(score, 2))
                        if step <= 400 and score < best:
                            best, choice = score, step
                            weights = {k: v.cpu() for k, v in net.state_dict().items()}
            states.append(weights)
            net.load_state_dict(weights)
            with torch.no_grad():
                predictions.append(.8*net(test[0][:, :size]).flatten())
            print(name, seed, curve, choice, round(time.monotonic()-start, 2))
        estimate = torch.stack(predictions).mean(0)
        print(name, "check", errors(estimate, *test[1:]).tolist(),
              "mean corrections", [float(estimate[test[0][:, 0] == r].mean()*CENTS) for r in (0, 1)])
        state["word_accents"]["turn_register"] = dict(size=size, width=width, states=states)
        if name in ("cue", "report"):
            state["word_accents"]["turn_register"]["attribution"] = True
        torch.save(state, output/f"{name}.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--attribution", action="store_true")
    args = cli.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    freeze(args.parent, args.folder/"controls.pt")
    label(args.folder/"controls.pt", args.folder/"data.pt")
    fit(args.parent, args.folder/"data.pt", args.folder/"fit",
        controls=args.folder/"controls.pt" if args.attribution else None)
