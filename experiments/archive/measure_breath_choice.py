#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure elapsed clause time including internal gaps by predicted breath risk."""

import argparse
import json
from pathlib import Path

import numpy as np

from inference.frontend.text import WORD
from experiments.archive.breath_choice import choice, matrix
from experiments.archive.clause_syntax import parser
from experiments.archive.measure_phrase_register import readings
from inference.frontend.lexicon import phrase_parts


def compare(bank, runs):
    model = json.loads((bank/"phrase-model.json").read_bytes())
    parse = parser(bank/"english.udpipe")
    weights = model["breath_choice"]["choice"]
    data = [readings(path) for path in runs]
    groups = {"all": [], "low": [], "medium": [], "high": []}
    for case in sorted({name for name, _ in data[0]}):
        label, = (runs[0]/"synth/cori").glob(case+"--*.lab")
        parts = phrase_parts(label.read_text(), model["linked_commas"], model["trailing_commas"])
        pos = 0
        for part in parts:
            words = WORD.findall(part)
            start = pos
            pos += len(words)
            if len(words) < 4:
                continue
            keys = [(case, i) for i in range(start, pos)]
            if not all(k in run for run in data for k in keys):
                continue
            errors = []
            for run in data:
                if [run[k]["word"] for k in keys] != words:
                    raise ValueError("Mismatched clause text")
                first, last = run[keys[0]], run[keys[-1]]
                original = float(last["original_end"])-float(first["original_start"])
                generated = float(last["generated_end"])-float(first["generated_start"])
                errors.append(round(1000*(generated-original)))
            _, _, risk = choice(matrix(words, parse), weights)
            groups["all"].append(errors)
            groups["low" if risk < .1 else "medium" if risk < .4 else "high"].append(errors)
    for name, rows in groups.items():
        if rows:
            x = np.asarray(rows)
            print(name, len(rows), "total ms", x.sum(axis=0), "mean absolute ms",
                  np.abs(x).mean(axis=0).round(1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank", type=Path)
    cli.add_argument("runs", type=Path, nargs="+")
    args = cli.parse_args()
    compare(args.bank, args.runs)
