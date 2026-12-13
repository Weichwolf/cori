#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze a text-only inventory pass, then map supervised pitch by voiced word phase."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import frame_inputs, load_network, read_lexicon, extend_uk
from training.corpus.control_data import check
from training.corpus.splits import VALID
from experiments.neural.accent_trials import evaluate, predict_controls, train


def passages(units):
    """Keep adjacent complete clauses of a clip together, respecting alignment holes."""
    passage = []
    for unit in units:
        if passage and (passage[-1][1] != unit[0] or passage[-1][3] != unit[2]):
            yield passage
            passage = []
        passage.append(unit)
    if passage:
        yield passage


def word_clock(x):
    # The first frame centre is half a frame from the left edge.
    first = x[:, -1] < -1+2/(7*np.exp(x[:, -2]))
    return np.cumsum(first & (x[:, 7] == 1))-1


def voiced_targets(words, active, labels, hz):
    """Match ranks within each word. Words missing either voiced span have zero weight."""
    result = np.zeros(len(words), dtype=np.float32)
    keep = (labels >= 0) & (hz > 0)
    indices = np.flatnonzero(active & (words >= 0))
    if not len(indices) or not keep.any():
        return result
    source = labels[keep]
    ids = words[indices]
    left, right = np.searchsorted(source, ids), np.searchsorted(source, ids, side="right")
    start, stop = np.searchsorted(ids, ids), np.searchsorted(ids, ids, side="right")
    phase = (np.arange(len(ids))-start+.5)/(stop-start)
    pos = left+(phase*(right-left)).astype(int)
    valid = right > left
    result[indices[valid]] = hz[keep][pos[valid]]
    return result


@torch.no_grad()
def prepare(work, state, word_targets=None, *, predictions_only=False):
    if not state.get("clauses") or any(k in state for k in ("accent", "questions")):
        raise ValueError("Expected the Duet base reader")
    units = json.loads((work/"clause-units.json").read_bytes())
    for name in units:
        check(dict(id=name, track=int(name.split("-")[0]), role="inventory"))
    lex = read_lexicon(work/"hard20/pronunciation.dict")
    missing = sorted({w for rows in units.values() for r in rows for w in r[4] if w not in lex})
    if missing:
        extend_uk(lex, missing)
    net = load_network(state)
    # Append stress cues for the residual only. Duet reads the original columns.
    annotated = dict(state, stress=True)
    groups = [defaultdict(list), defaultdict(list)]
    inputs, records = [], []
    offset = 0
    for name, rows in sorted(units.items()):
        held = int(name.split("-")[0]) in VALID
        for part in passages(rows):
            text = " ".join(" ".join(words)+mark for _, _, _, _, words, mark, _ in part)
            x = frame_inputs(net, text, lex, annotated)[0].numpy()
            words = word_clock(x)
            if words[-1]+1 != sum(len(r[4]) for r in part):
                raise ValueError(f"Word count mismatch in {name}")
            records.append((name, part, offset, words))
            groups[held][((len(x)+31)//32)*32].append((offset, len(x)))
            offset += len(x)
            inputs.append(x.astype(np.float16))
    print("predicted passages", [sum(map(len, g.values())) for g in groups], offset, flush=True)
    batches = [{k: torch.tensor(v, device="cuda") for k, v in g.items()} for g in groups]
    rows = torch.from_numpy(np.concatenate(inputs)).cuda()
    del inputs
    cache = predict_controls(net.cuda(), rows, batches)
    if predictions_only:
        return rows.cpu(), cache.cpu(), [{k: v.cpu() for k, v in g.items()} for g in batches]
    # Never use recorded phones, pitch or timings in the model inputs.
    active = ((cache[:, 1] > .5) & (rows[:, 2] != state["vocab"]["#"])).cpu().numpy()
    targets = np.zeros(len(rows), dtype=np.float32)
    if word_targets is not None:
        speech = (rows[:, 2] != state["vocab"]["#"]).cpu().numpy()
        predicted = cache[:, 0].cpu().numpy()
    previous = None
    for name, part, start, words in records:
        if previous != name:
            with np.load(work/"control-all"/(name+".npz")) as row:
                idx, f0, onset, labels = row["idx"], row["f0"], row["onset"], row["labels"]
            previous = name
        a, b, i, j = part[0][0], part[-1][1], part[0][2], part[-1][3]
        ids = idx[a:b]
        ref_words = onset[i:j].cumsum()[ids-i]-1
        if ref_words[-1] != words[-1]:
            raise ValueError(f"Alignment mismatch in {name}")
        span = slice(start, start+len(words))
        if word_targets is not None:
            word_targets(name, part, words, speech[span], predicted[span], active[span],
                         ref_words, labels[ids] != "#", f0[a:b])
        targets[span] = voiced_targets(words, active[span], ref_words, f0[a:b]*(labels[ids] != "#"))
    result = torch.cat([rows, torch.as_tensor(targets, device="cuda", dtype=rows.dtype)[:, None]], 1)
    return result, cache, *batches


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", nargs="+", type=int, default=[327, 328])
    cli.add_argument("--steps", type=int, default=1500)
    cli.add_argument("--architectures", nargs="+", choices=["base", "detail", "split"],
                     default=["base", "detail", "split"])
    cli.add_argument("--losses", nargs="+", choices=["spread", "phrase"], default=["spread", "phrase"])
    args = cli.parse_args()
    if args.steps < 1:
        cli.error("Expected positive training steps")
    args.output.mkdir()
    torch.set_num_threads(1)
    state = torch.load(args.work/"duet/attention.pt", map_location="cpu", weights_only=True)
    data = prepare(args.work, state)
    print("Duet", evaluate(None, data[0], data[1], data[3]), flush=True)
    for mode in args.losses:
        for seed in args.seeds:
            for arch in args.architectures:
                prefix = "" if mode == "spread" else mode
                folder = args.output/f"{prefix}{arch}{seed}"
                train(state, data, folder, mode, seed, args.steps, arch)
