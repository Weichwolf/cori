# SPDX-License-Identifier: GPL-3.0-only
"""Fit period timing in direct speech from three catalogue inventories."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from inference.frontend.clauses import clauses
from inference.models.reading_turns import enabled, inputs, network, seams
from training.corpus.control_data import check

CONFIG = dict(quoted_periods=True, buffered=True)
BOOKS = {"moving-pictures": range(801, 821), "secret-agent-v2": range(501, 511),
         "seacole": range(701, 715)}


def examples(sources):
    for book, tracks in BOOKS.items():
        root = sources/book/"inventory"
        units = json.loads((root/"clause-units.json").read_bytes())
        for row in json.loads((root/"dialogue.json").read_bytes()):
            check(row)
            track, text, key = row["track"], row["text"], row["id"]
            if track not in tracks:
                raise ValueError("Unexpected inventory chapter")
            parts = units.get(key, [])
            if list(clauses(text, complete=True)) != [(u[4], u[5]) for u in parts]:
                continue
            candidates = [s for s in seams(text) if enabled(s, CONFIG)]
            if not candidates:
                continue
            with np.load(root/"control-all"/f"{key}.npz") as data:
                speech = data["labels"][data["idx"]] != "#"
            for seam in candidates:
                i = seam[0]
                a, b = parts[i:i+2]
                if a[1] != b[0] or a[3] != b[2]:
                    continue
                left = np.flatnonzero(speech[a[0]:a[1]])
                right = np.flatnonzero(speech[b[0]:b[1]])
                if len(left) and len(right):
                    gap = (b[0]+right[0]-a[0]-left[-1]-1)/100
                    yield track, seam, gap


def fit(sources, parent, output):
    output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    tracks, rows, targets = zip(*examples(sources))
    y = torch.tensor(targets, device="cuda", dtype=torch.float32)
    split = torch.tensor(tracks, device="cuda") % 5
    dev, test = split == 3, split == 2
    train = ~(dev | test)
    median = y[train].median()
    for mask in (train, dev, test):
        print("N, quartiles, baseline and constant MAE ms", int(mask.sum()),
              np.round(np.percentile(y[mask].cpu().numpy()*1000, [25, 50, 75])),
              *(round(float((y[mask]-p).abs().mean()*1000), 2) for p in (.778, median)))
    state = torch.load(parent, map_location="cpu", weights_only=True)
    if "turns" in state:
        raise ValueError("Expected a reader without a turn head")
    steps = (10, 25, 50, 100, 200, 400, 800)
    choices = []
    for mode, width in (("context", 8), ("context", 32), ("cohesion", 32)):
        x = inputs(rows, mode, "cuda")
        traces, weights = [], []
        for seed in (1211, 1212, 1213):
            torch.manual_seed(seed)
            model = network(x.shape[1], width).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=.004)
            trace, saved = [], []
            start = time.monotonic()
            for step in range(1, steps[-1]+1):
                model.train()
                loss = F.smooth_l1_loss(model(x[train])[:, 0], y[train], beta=.10)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                if step in steps:
                    model.eval()
                    with torch.no_grad():
                        trace.append(model(x)[:, 0].cpu())
                    saved.append({k: v.cpu() for k, v in model.state_dict().items()})
            traces.append(torch.stack(trace))
            weights.append(saved)
            print(mode, width, seed, round(time.monotonic()-start, 2), flush=True)
        preds = torch.stack(traces).mean(0).cuda().clamp(.12, 2.2)
        errors = (preds-y).abs()*1000
        curve = errors[:, dev].mean(1)
        k = int(curve.argmin())
        print("dev", curve.cpu().numpy().round(1), "step", steps[k])
        config = dict(CONFIG, mode=mode, width=width, states=[w[k] for w in weights])
        choices.append((float(curve[k]), config, errors[k, test]))
    _, config, _ = min(choices, key=lambda c: c[0])
    for _, candidate, errors in choices:
        print(candidate["mode"], candidate["width"], "check MAE", round(float(errors.mean()), 1))
    print("selected", config["mode"], config["width"])
    torch.save(dict(state, turns=config), output/"context.pt")
    torch.save(dict(state, waveform_turns=config), output/"waveform.pt")
    constant = network(4, 1)
    with torch.no_grad():
        constant[-1].weight.zero_()
        constant[-1].bias.fill_(float(median))
    fixed = dict(CONFIG, mode="layout", width=1, states=[constant.state_dict()])
    torch.save(dict(state, turns=fixed), output/"fixed.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sources", "parent", "output"):
        parser.add_argument(name, type=Path)
    fit(**vars(parser.parse_args()))
