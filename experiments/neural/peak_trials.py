#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare sentence context and supervision of the highest pitched word."""

import argparse
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.fit.sentence_pitch import WORK, indices, objective, fit, examples, SentencePitch
from inference.models.reading_prominence import inputs, sentence_model


def features(parts, rows, joined):
    """Pack batches without splitting sentences or joining across a recording gap."""
    result, batch = [], []
    start = end = 0
    for words, mark, prev, _ in parts:
        if len(batch) >= 96 and (not prev or prev in (".", "!", "?")):
            result.append(inputs(batch, rows[start:end, 0], True, joined=joined))
            batch = []
            start = end
        batch.append((words, mark, prev))
        end += len(words)
    if end != len(rows):
        raise ValueError("Mismatched word features")
    result.append(inputs(batch, rows[start:end, 0], True, joined=joined))
    return torch.cat(result)


def peak_loss(rows, scores, weight):
    """Match soft rankings of word maxima, reporting top choice and its shortfall."""
    loss, stats = objective(rows, scores, 1.6)
    keep = (rows[..., 3:5] >= 2) & (rows[..., 8:10] >= 2)
    active = keep.any(-1).sum(-1) >= 4

    def peaks(x):
        return x.masked_fill(~keep, -100).amax(-1)

    def average(x):
        return (x*active).sum()/active.sum().clamp_min(1)

    pred = peaks(rows[..., 1:3]+.5*scores[..., 1:])
    target = peaks(rows[..., 6:8])
    # Compare relative prominence. A uniform register change has zero effect.
    logp = (pred/.45).log_softmax(-1)
    q = (target/.45).softmax(-1)
    rank = average(-(q*logp).sum(-1))
    with torch.no_grad():
        chosen = pred.argmax(-1, keepdim=True)
        peak = target.amax(-1)
        gap = peak-target.gather(1, chosen).squeeze(1)
        height = (peak-pred.amax(-1)).abs()
        cents = 240/math.log(2)
        extra = torch.stack((average(gap)*cents, average(height)*cents, average((gap == 0).float())*100))
    return loss+weight*rank, torch.cat((stats, extra))


@torch.no_grad()
def ensemble(config, x, rows, held):
    net = sentence_model(config).cuda().eval()
    scores = []
    valid = held >= 0
    for state in config["states"]:
        net.load_state_dict(state)
        scores.append(net(x[held], valid))
    pred = torch.stack(scores).mean(0)
    return peak_loss(rows[held].masked_fill(~valid[..., None], 0), pred, 0)[1].cpu()


def criterion(curve):
    return curve[..., 0]+.6*curve[..., 1]+.15*curve[..., 4]+.25*curve[..., 5]


MODES = {"clause": (False, 0.), "rank": (False, .35), "joined": (True, 0.),
         "joint": (True, .35), "strong": (True, 1.), "light": (True, .08)}


def run(parts, rows, state, args):
    train, held = indices(parts, "cuda")
    rows = rows.cuda()
    torch.set_float32_matmul_precision("high")
    print("sentences", train.shape, held.shape)
    for joined in (False, True):
        x = features(parts, rows, joined)
        if not joined:
            print("parent", ensemble(state["prominence"], x, rows, held).tolist())
        for name, (context, weight) in MODES.items():
            if name not in args.modes or context != joined:
                continue
            print("mode", name, flush=True)
            models, curves = zip(*(fit(x, rows, train, held, 128, 2, weight, seed, args.epochs,
                                      loss_fn=peak_loss) for seed in args.seeds))
            mean = torch.stack(curves).mean(0)
            best = int(criterion(mean).argmin())
            epoch = models[0][best][0]
            config = dict(width=128, depth=2, mode="pitch", semantic=True, joined=joined,
                          seeds=args.seeds, epoch=epoch, rank_weight=weight,
                          states=[m[best][1] for m in models])
            stats = ensemble(config, x, rows, held)
            print("chosen", name, epoch, stats.numpy().round(2), round(float(criterion(stats)), 2),
                  flush=True)
            if epoch:
                folder = args.output/name
                folder.mkdir()
                torch.save(dict(state, prominence=config), folder/"attention.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    cli.add_argument("--seeds", type=int, nargs="+", default=[437, 438, 439, 440])
    cli.add_argument("--epochs", type=int, default=12)
    args = cli.parse_args()
    if args.epochs < 1:
        cli.error("Expected positive epochs")
    torch.set_num_threads(1)
    args.output.mkdir()
    state = torch.load(WORK/"punctS/selected/attention.pt", map_location="cpu", weights_only=True)
    parent = {k: v for k, v in state.items() if k != "prominence"}
    run(*examples(parent), state, args)
