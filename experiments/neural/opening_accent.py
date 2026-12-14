# SPDX-License-Identifier: GPL-3.0-only
"""Compare first content word pitch and duration corrections on inventory sentences."""

import argparse
from itertools import groupby
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.neural.spectral_clock import digest
from experiments.neural.word_label_trials import CENTS
from inference.models.reading_opening import Opening, features, opening
from inference.models.reading_word_accent import WordAccent
from training.corpus.control_data import check
from training.corpus.splits import VALID


@torch.no_grad()
def prepare(parent, cache, output):
    controls, labels = [torch.load(cache/f"{name}.pt", weights_only=True, map_location="cpu")
                        for name in ("controls", "labels")]
    if controls["parent"] != labels["parent"] or controls["parent"] != digest(parent):
        raise ValueError("Cache parent mismatch")
    config = torch.load(parent, weights_only=True, map_location="cpu")["word_accents"]
    data, manifests = [], {}
    for (root, name), group in groupby(zip(controls["rows"], labels["rows"], strict=True),
                                       key=lambda pair: pair[0][:2]):
        track = int(name.partition("-")[0])
        if root not in manifests:
            path = Path(root)/"four-books" if track < 400 else Path(root)
            manifests[root] = {r["id"]: r for r in json.loads((path/"clips.json").read_bytes())}
        check(manifests[root][name])
        with np.load(Path(root)/"control-all"/f"{name}.npz") as source:
            onset, idx, phones = (source[k] for k in ("onset", "idx", "labels"))
        for (_, _, units, held, x, base), (inner, book, rows, clock, target) in group:
            expected = track in VALID if track < 400 else track%5 == 3
            if held != expected or book != track//100:
                raise ValueError("Unexpected inventory split")
            if held != inner or not torch.equal(rows, x) or not torch.equal(clock, base):
                raise ValueError("Mismatched controls and labels")
            tokens = [w for unit in units for w in unit[4]]
            i = opening(tokens)
            if i is None:
                continue
            a, b = units[0][0], units[-1][1]
            start, end = units[0][2], units[-1][3]
            ids = idx[a:b]
            words = onset[start:end].cumsum()[ids-start]-1
            duration = 10*int(((words == i) & (phones[ids] != "#")).sum())
            if duration > 0 and base[i, 0] > 0:
                data.append((held, track, x.float(), i, base[i], duration, target[i]))
    if {t for h, t, *_ in data if h} & {t for h, t, *_ in data if not h}:
        raise ValueError("Overlapping chapters")
    net = WordAccent().cuda().eval()
    result = []
    for start in range(0, len(data), 128):
        batch = data[start:start+128]
        x = torch.nn.utils.rnn.pad_sequence([r[2] for r in batch], batch_first=True).cuda()
        valid = torch.arange(x.shape[1], device="cuda") < x.new_tensor([len(r[2]) for r in batch])[:, None]
        values = []
        for state in config["states"]:
            net.load_state_dict(state)
            values.append(net(x, valid))
        offsets = torch.stack(values).mean(0).cpu()
        for j, (held, track, row, i, base, duration, target) in enumerate(batch):
            pitch = base[1:3]+offsets[j, i]
            valid_pitch = (base[3:] >= 2) & (target[:, 1] >= 2)
            result.append((held, track, features(row, i, False), features(row, i, True),
                           torch.cat((base[:1], pitch)), torch.cat((base.new_tensor([duration]), target[:, 0])),
                           valid_pitch))
    torch.save(dict(parent=controls["parent"], rows=result), output)
    print(len(result), "opening words", flush=True)


def errors(pred, base, target, support):
    duration = base[:, 0]*pred[:, 0].exp()-target[:, 0]
    pitch = (base[:, 1:]+pred[:, 1:]-target[:, 1:])*CENTS
    return duration, pitch[support], pitch.diff(dim=1)[support.all(1)]


def measure(pred, batch):
    return [float(e.abs().mean()) for e in errors(pred, *batch)]


def fit(parent, cache, output):
    data = torch.load(cache, weights_only=True, map_location="cpu")
    if data["parent"] != digest(parent):
        raise ValueError("Expected original reader")
    state = torch.load(parent, weights_only=True, map_location="cpu")
    output.mkdir(parents=True)
    train, dev = [tuple(torch.stack(items).cuda() for items in zip(
        *(row[2:] for row in data["rows"] if row[0] == held), strict=True)) for held in (False, True)]
    baseline = measure(torch.zeros_like(dev[2]), dev[2:])
    result = dict(parent=baseline, counts=[len(train[0]), len(dev[0])], runs={})
    print(result, flush=True)
    for mode, width, index in (("local", 32, 0), ("context", 64, 1)):
        states, runs, predictions = [], {}, []
        for seed in (1081, 1082):
            torch.manual_seed(seed)
            model = Opening(train[index].shape[1], width).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=.001)
            rng = torch.Generator(device="cuda").manual_seed(seed)
            start = time.monotonic()
            best, curve = float("inf"), {}
            for step in range(1, 601):
                ids = torch.randint(len(train[0]), (128,), device="cuda", generator=rng)
                opt.zero_grad(set_to_none=True)
                out = model.train()(train[index][ids])
                err = errors(out, *(field[ids] for field in train[2:]))
                loss = sum(weight*F.smooth_l1_loss(e/scale, torch.zeros_like(e))
                           for e, scale, weight in zip(err, (50, 140, 100), (1., 1., .4), strict=True))
                (loss+.1*out.square().mean()).backward()
                opt.step()
                if step in (25, 75, 150, 300, 600):
                    with torch.no_grad():
                        prediction = model.eval()(dev[index])
                        curve[step] = measure(prediction, dev[2:])
                    score = np.mean(np.divide(curve[step], baseline))
                    if score < best:
                        best, chosen, selected = score, prediction, step
                        weights = {key: value.cpu().clone() for key, value in model.state_dict().items()}
            states.append(weights)
            predictions.append(chosen)
            runs[seed] = dict(step=selected, curve=curve, seconds=time.monotonic()-start)
            print(mode, seed, runs[seed], flush=True)
        ensemble = measure(torch.stack(predictions).mean(0), dev[2:])
        result["runs"][mode] = dict(fits=runs, ensemble=ensemble)
        print(mode, ensemble, flush=True)
        config = dict(semantic=bool(index), width=width, states=states)
        torch.save(dict(state, word_accents=dict(state["word_accents"], opening=config)), output/f"{mode}.pt")
    (output/"results.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "fit"))
    for field in ("parent", "cache", "output"):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    (prepare if args.stage == "prepare" else fit)(args.parent, args.cache, args.output)
