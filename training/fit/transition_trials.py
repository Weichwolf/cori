#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Learn the pitch and relative word duration changes across quotation boundaries."""

import argparse
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.fit.dialogue_trials import WORK, masks, features, examples, parent_scores, indices
from training.fit.sentence_pitch import fit
from inference.models.reading_dialogue import Transition, switches, positions


def groups(parts, device):
    # A blank previous mark denotes the start of each intact aligned passage.
    return indices([(w, m, "," if prev else "", v) for w, m, prev, v in parts], device)


def measure(rows, scores, weight):
    valid = rows[..., 0] > 0
    flags = rows[..., 10]
    edges = switches(flags, valid)
    region = positions(flags, valid).ne(0).any(-1)
    voiced = (rows[..., 3:5] >= 2) & (rows[..., 8:10] >= 2)
    pair = voiced[:, 1:, 0] & voiced[:, :-1, 1] & (edges != 0)
    pitch = rows[..., 1:3]+.5*scores[..., 1:]-rows[..., 6:8]
    jump = pitch[:, 1:, 0]-pitch[:, :-1, 1]
    duration = scores[..., 0]*.2
    pace = (rows[..., 0].clamp_min(1)/rows[..., 5].clamp_min(1)).log()+duration
    change = pace[:, 1:]-pace[:, :-1]
    ms = rows[..., 0]*duration.exp()-rows[..., 5]

    def avg(x, keep):
        return (x*keep).sum()/keep.sum().clamp_min(1)

    def robust(x, keep, beta):
        return avg(F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none", beta=beta), keep)

    words = voiced & region[..., None]
    local = robust(pitch, words, .25)+2*robust(pace, region, .1)
    contrast = robust(jump, pair, .25)+2*robust(change, edges != 0, .1)
    cents = 240/math.log(2)
    diagnostics = torch.stack([avg(jump.abs(), pair)*cents, avg(change.abs(), edges != 0)*100,
                               avg(pitch.abs(), words)*cents, avg(ms.abs(), region),
                               avg(jump.abs(), pair & (edges > 0))*cents,
                               avg(jump.abs(), pair & (edges < 0))*cents])
    return local+weight*contrast, diagnostics


MODES = {"position": (24, 0, 1.), "word": (48, 1, 1.), "semantic": (64, 2, 1.),
         "independent": (48, 1, 0.), "strong": (48, 1, 3.)}


def run(parts, rows, x, flags, state, args):
    rows, x, flags = rows.cuda(), x.cuda(), flags.cuda()
    parent = parent_scores(state["prominence"], x, torch.cat(indices(parts, "cuda")))
    x = torch.cat((x, parent, flags[:, None]), 1)
    rows = torch.cat((rows, flags[:, None]), 1)
    rows[:, 1:3] += .5*parent
    selected = []
    for ids in groups(parts, "cuda"):
        edges = switches(flags[ids], ids >= 0)
        chosen = ids[edges.ne(0).any(1)]
        selected.append(chosen)
        print("passages", len(chosen), "enter", int((edges > 0).sum()), "exit", int((edges < 0).sum()))
    train, held = selected
    valid = held >= 0
    y = rows[held].masked_fill(~valid[..., None], 0)
    print("parent", measure(y, torch.zeros_like(y[..., :3]), 0)[1].tolist())
    args.output.mkdir()
    torch.set_float32_matmul_precision("high")
    for name in args.modes:
        width, depth, weight = MODES[name]
        print(name, flush=True)
        models, curves = zip(*(fit(x, rows, train, held, width, depth, weight, seed, args.epochs,
                                   loss_fn=measure, factory=Transition) for seed in args.seeds))
        mean = torch.stack(curves).mean(0)
        best = 1+int((mean[1:, :4].sum(-1)).argmin())
        config = dict(width=width, depth=depth, states=[m[best][1] for m in models],
                      seeds=args.seeds, epoch=models[0][best][0], transition=True)
        with torch.no_grad():
            net = Transition(width, depth).cuda().eval()
            pred = []
            for weights in config["states"]:
                net.load_state_dict(weights)
                pred.append(net(x[held], valid))
            score = measure(y, torch.stack(pred).mean(0), weight)[1]
            print("chosen", name, config["epoch"], sum(p.numel() for p in net.parameters()),
                  score.cpu().numpy().round(3), flush=True)
        folder = args.output/name
        folder.mkdir()
        torch.save(dict(state, prominence=dict(state["prominence"], dialogue=config)), folder/"attention.pt")


@torch.no_grad()
def prepare(work, state):
    """Freeze parent predictions for all intact passages with a quotation change."""
    import numpy as np
    from experiments.neural.transition_playback import scripts, summarize, word_clock, STEP, RATE, VALID
    from inference.cli import load_network, frame_inputs, read_lexicon
    lexicon = read_lexicon(WORK/"hard20/pronunciation.dict")
    net = load_network(state)
    predicted, parts, labels, records = [], [], [], []
    for name, part, text, flags in scripts(work, include_train=True):
        frames = frame_inputs(net, text, lexicon, state)[0]
        previous = ""
        for _, _, _, _, words, mark, _ in part:
            parts.append((words, mark, previous, int(name.split("-")[0]) in VALID))
            previous = mark
        records.append((name, part))
        labels.extend(flags.tolist())
        predicted.append(frames)
        if len(records)%100 == 0:
            print("generated", len(records), flush=True)
    net.cuda()
    inputs = []
    for frames in predicted:
        x = frames.cuda()[None]
        _, _, pitch, voice, _ = net(x, torch.ones(x.shape[:2], dtype=torch.bool, device="cuda"))
        inputs.append(summarize(word_clock(frames.numpy()), frames[:, 2].numpy() != state["vocab"]["#"],
                                pitch[0].cpu().numpy(), voice[0].cpu().numpy() > 0, 1000*STEP/RATE))
    rows = []
    for (name, part), pred in zip(records, inputs, strict=True):
        a, b, i, j = part[0][0], part[-1][1], part[0][2], part[-1][3]
        with np.load(work/"control-all"/(name+".npz")) as data:
            ids = data["idx"][a:b]
            hz = data["f0"][a:b]
            words = data["onset"][i:j].cumsum()[ids-i]-1
            real = summarize(words, data["labels"][ids] != "#", 5*np.log(hz.clip(min=1)/194), hz > 0, 10)
        rows.append(np.column_stack([pred, real]))
    return parts, torch.tensor(np.concatenate(rows), dtype=torch.float32), torch.tensor(labels)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=[463, 464, 465, 466])
    cli.add_argument("--epochs", type=int, default=24)
    cli.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    cli.add_argument("--inventory", type=Path)
    args = cli.parse_args()
    if args.epochs < 1:
        cli.error("Expected positive epochs")
    torch.set_num_threads(1)
    state = torch.load(WORK/"attribution/attention.pt", weights_only=True, map_location="cpu")
    parent = {k: v for k, v in state.items() if k != "prominence"}
    if args.inventory:
        parts, rows, flags = prepare(args.inventory, parent)
    else:
        parts, rows = examples(parent)
        flags = masks(WORK, parts)
    run(parts, rows, features(parts, rows.cuda(), False), flags, state, args)
