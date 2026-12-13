#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Balanced blind comparisons with mirrored repeats and identical controls."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import secrets
import sys

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.evaluation.listening_pairs import normalize


def plan(keys, seed):
    if not keys or len(keys)%4:
        raise ValueError("Expected a multiple of four prompts")
    rng = random.Random(seed)
    keys = sorted(keys)
    rng.shuffle(keys)
    halves = [[], []]
    for i, key in enumerate(keys):
        left = i%2
        pair = [key, left, 1-left]
        mirror = [key, 1-left, left]
        same = [key, left, left]
        if i < len(keys)//2:
            a, b = pair, mirror
        else:
            a, b = (same, pair) if i%4 < 2 else (pair, same)
        halves[0].append(a)
        halves[1].append(b)
    for group in halves:
        rng.shuffle(group)
    return halves[0]+halves[1]


def build(first, second, output, seed):
    folders = [first, second]
    reports = [json.loads((p/"report.json").read_bytes()) for p in folders]
    cases = [{k: v["text"] for k, v in r["cases"].items()} for r in reports]
    if cases[0] != cases[1] or any(not k.isidentifier() for k in cases[0]):
        raise ValueError("Prompt mismatch")
    rows = plan(cases[0], seed)
    output.mkdir()
    for i, (key, a, b) in enumerate(rows, 1):
        x, y = [normalize(folders[j]/(key+".wav")) for j in (a, b)]
        pair = np.concatenate([x, np.zeros(11025), y])
        pcm = np.rint(pair*(30000/abs(pair).max())).astype(np.int16)
        if a != b and np.array_equal(pcm[:len(x)], pcm[-len(y):]):
            raise ValueError("No contrast")
        wavfile.write(output/f"{i:02}.wav", 22050, pcm)
    result = dict(seed=seed, models=[r["sha256"] for r in reports], rows=rows)
    (output/"key.json").write_text(json.dumps(result, indent=2))


def decode(rows, votes):
    if len(votes) != len(rows) or set(votes)-set("12-"):
        raise ValueError("One vote per pair required")
    first, repeats, controls = {}, {}, Counter()
    for (key, a, b), vote in zip(rows, votes):
        if a == b:
            controls[vote] += 1
            continue
        choice = "-" if vote == "-" else "W" if (a, b)[int(vote)-1] else "L"
        (repeats if key in first else first)[key] = choice
    print("primary", Counter(first.values()), "identical", controls)
    print("repeats", Counter(first[k]+v for k, v in repeats.items()))
    print("positions", Counter(votes))
    print("primary by key", sorted(first.items()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--models", type=Path, nargs=2)
    cli.add_argument("--seed", type=int, default=secrets.randbits(64))
    cli.add_argument("--votes")
    args = cli.parse_args()
    if args.votes:
        key = json.loads((args.output/"key.json").read_bytes())
        print("seed", key["seed"])
        decode(key["rows"], args.votes)
    elif args.models:
        build(*args.models, args.output, args.seed)
    else:
        cli.error("Specify --models or --votes")
