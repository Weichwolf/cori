#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Leave one inventory book out of pause correction training at a time."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.fit.turn_trials import SEEDS, WORK, fit, inputs, seams
from experiments.neural.pace_score import clock
from experiments.neural.turn_data import training_data
from experiments.neural.transition_playback import paired
from inference.models.reading_turns import network, eligible
from inference.frontend.clauses import clauses
from inference.cli import frame_inputs, load_network, read_lexicon
from inference.models.vocoder import RATE, STEP


def screen(data):
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    model = load_network(state)
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    all_rows, meta = [], []
    for name, text, gaps in data:
        book = int(name.split("-")[0])//100
        rows = list(seams(text))
        controls = frame_inputs(model, text, lex, state)[0].numpy()
        _, baseline = clock(controls, state["vocab"]["#"])
        ends = np.cumsum([len(words) for words, _ in clauses(text, complete=True)])
        for row in rows:
            k = row[0]
            actual = gaps[k]
            item = dict(book=book, key=name, actual=actual, mark=row[2][0][1])
            item["eligible"] = eligible(row)
            item["base"] = float(baseline[ends[k]]*STEP*1000/RATE-actual)
            all_rows.append(row)
            meta.append(item)
    x = inputs(all_rows, "context", "cuda")
    y = torch.tensor([r["actual"]/1000 for r in meta], device="cuda")
    for book in sorted({r["book"] for r in meta}):
        ids = torch.tensor([i for i, r in enumerate(meta) if r["book"] != book], device="cuda")
        test = [i for i, r in enumerate(meta) if r["book"] == book]
        if not test:
            continue
        preds = []
        net = network(x.shape[1], 32).cuda().eval()
        for seed in SEEDS:
            net.load_state_dict(fit(x, y, ids, None, 32, seed, 800))
            with torch.no_grad():
                preds.append(net(x[test]).flatten())
        predicted = torch.stack(preds).mean(0).clamp(.12, 2.2)
        ms = ((predicted*RATE/STEP).round()*1000*STEP/RATE).tolist()
        for i, value in zip(test, ms):
            r = meta[i]
            r["error"] = dict(inverted=r["base"], context=value-r["actual"])
    return meta


def blend_report(rows):
    """Screen mixed durations on already frozen inventory predictions."""
    for r in rows:
        candidate = r["error"]["context"]+r["actual"]
        base = r["error"]["inverted"]+r["actual"]
        frames = round(.5*(candidate+base)*RATE/(1000*STEP))
        r["mixed"] = dict(inverted=r["base"], blend=frames*1000*STEP/RATE-r["actual"])
    for label in ("all", ".", "?", "!", 0, 1, 2, 3):
        subset = [r for r in rows if label in ("all", r["mark"], r["book"])]
        if subset:
            print("blend", label, len(subset), np.abs([list(r["mixed"].values()) for r in subset]).mean(0).round(2),
                  paired(subset, "mixed", "inverted", "blend"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    root = cli.parse_args().folder
    torch.set_num_threads(1)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    rows = screen(training_data(root/"train.json"))
    (root/"transfer.json").write_text(json.dumps(rows))
    for selective in (False, True):
        print("selective" if selective else "all boundaries")
        for label in ("all", ".", "?", "!", 0, 1, 2, 3):
            subset = [r for r in rows if label in ("all", r["mark"], r["book"])
                      and (not selective or r["eligible"])]
            if subset:
                print(label, len(subset), np.abs([list(r["error"].values()) for r in subset]).mean(0).round(2),
                      paired(subset, "error", "inverted", "context"))
    blend_report(rows)
