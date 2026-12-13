#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Match a reference passage to two anonymous readings around reporting phrases."""

import argparse
import json
from pathlib import Path
import random
import secrets
import sys

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.style_targets import WORK, records, word_clock, RATE, STEP, VALID
from experiments.evaluation.listening_pairs import normalize


def panel(folder, candidate, output, seed):
    rng = random.Random(seed)
    data = records(WORK/"dash-joins", True)
    rows = json.loads((folder/"style.json").read_bytes())
    output.mkdir()
    order = {}
    for row in rows:
        if not row["tag"]:
            continue
        k, start = row["key"], row["start"]
        name, group, _, _ = data[k]
        if int(name.split("-")[0]) not in VALID:
            raise ValueError("Validation only")
        a, b, i, j = group[0][0], group[-1][1], group[0][2], group[-1][3]
        with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as d:
            words = d["onset"][i:j].cumsum()[d["idx"][a:b]-i]-1
        clips = []
        key = f"{k}-{start}"
        order[key] = rng.randrange(2)
        options = ["inverted", candidate]
        for m in ("", options[order[key]], options[1-order[key]]):
            if m:
                words = word_clock(np.load(folder/m/(k+".npy")))
            centre = np.searchsorted(words, start)*(STEP/RATE if m else .01)
            w = normalize(folder/m/(k+".wav"))
            clip = w[max(0, round((centre-1.2)*RATE)):round((centre+1.6)*RATE)].copy()
            edge = np.linspace(0, 1, 220)
            clip[:220] *= edge
            clip[-220:] *= edge[::-1]
            clips.extend([clip, np.zeros(6615)])
        out = np.concatenate(clips)
        wavfile.write(output/(key+".wav"), RATE, np.rint(30000*out/abs(out).max()).astype(np.int16))
    (output/"key.json").write_text(json.dumps(dict(seed=seed, first=order), indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("candidate")
    cli.add_argument("output", type=Path)
    cli.add_argument("--seed", type=int, default=secrets.randbits(64))
    args = cli.parse_args()
    panel(args.folder, args.candidate, args.output, args.seed)
