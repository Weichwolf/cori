#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Separate the value of a learned contour inventory from text-specific selection."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.code_prior import indices, examples, condition, metrics, labels, setup
from inference.models.reading_prominence import sentence_model


@torch.inference_mode()
def audit(cache, teachers, models):
    data = torch.load(cache, weights_only=True, map_location="cpu")
    train, inner = indices(data)
    all_rows = data["rows"].cuda()
    rows, grid, features = examples(all_rows, inner)[:3]
    inputs = [examples(all_rows, train)[2], features]
    x = condition(data["x"], data["rows"][:, :5]).cuda()[inner]
    valid = inner >= 0
    for model in models:
        config = torch.load(model/"attention.pt", weights_only=True, map_location="cpu")["prominence"]
        if config["choice"] != "mean" or config["residual"]:
            raise ValueError("Audit expects pure probability means")
        size = config["codes"]
        net = sentence_model(config).cuda().eval()
        variants = []
        for seed, state in zip(config["seeds"], config["states"], strict=True):
            book, (codes, actual) = labels(teachers, size, seed, inputs)
            net.load_state_dict(state)
            torch.testing.assert_close(net.book.cpu(), book)
            prediction, logits = net.predict(x, valid)
            freq = codes.bincount(minlength=size).float()/len(codes)
            constant = grid @ (freq @ net.book.flatten(1)).view(-1, 3)
            shuffled = grid @ (logits.roll(1, 0).softmax(1) @ net.book.flatten(1)).view(len(inner), -1, 3)
            hard = grid @ net.book[logits.argmax(1)]
            teacher = grid @ net.book[actual]
            variants.append(torch.stack([constant, shuffled, prediction, hard, teacher]))
        print(model.name, "pitch MAE, spread error, ms MAE, pitch correction RMS")
        for label, pred in zip(("frequency", "rotated", "mean", "top", "teacher"),
                               torch.stack(variants).mean(0), strict=True):
            keep = (rows[..., 3:5] >= 2) & (rows[..., 8:10] >= 2)
            rms = pred[..., 1:][keep].square().mean().sqrt()*173.12
            print(label, metrics(rows, pred).cpu().numpy().round(3), round(float(rms), 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("teachers", type=Path)
    cli.add_argument("models", nargs="+", type=Path)
    args = cli.parse_args()
    setup()
    audit(args.cache, args.teachers, args.models)
