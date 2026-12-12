#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze chapter-six neural readings before evaluating pitch range and elapsed time."""

import argparse
from pathlib import Path
import json
import os
import sys

import numpy as np
import parselmouth
import torch
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cori import WORK, predict, read_lexicon
from control_synth import write_pcm
from vocoder import RATE


def describe(path):
    rate, x = wavfile.read(path)
    signal = parselmouth.Sound(x.astype(np.float64)/32768, rate)
    pitch = signal.to_pitch(.01, 85, 420).selected_array["frequency"]
    voiced = pitch[pitch > 0]
    if not len(voiced):
        raise ValueError(f"No voiced frames in {path}")
    cents = 1200*np.log2(voiced/194)
    return np.array([len(x)/rate, len(voiced)/len(pitch), np.median(voiced),
                     np.std(cents), np.percentile(cents, 90)-np.percentile(cents, 10)])


def compare(root, output, cases):
    data = []
    for case in cases:
        y = describe(output/(case+".wav"))
        x = describe(root/"clips"/(case+"--original.wav"))
        data.append((x, y))
    report = np.asarray(data)
    original, generated = report.transpose(1, 0, 2)
    ratio = generated[:, 0]/original[:, 0]
    print("median seconds, voiced fraction, F0 Hz, F0 SD and P90-P10 cents")
    print("reference", np.median(original, axis=0).round(3))
    print("generated", np.median(generated, axis=0).round(3))
    print("median length ratio", round(np.median(ratio), 3))
    for i in np.argsort(abs(np.log(ratio)))[-3:]:
        print("duration outlier", cases[i], round(ratio[i], 3))
    (output/"summary.json").write_text(json.dumps(dict(zip(cases, report.tolist(), strict=True))))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--texts", type=Path, default=WORK/"hard20-wide")
    cli.add_argument("--dictionary", type=Path, default=WORK/"hard20/pronunciation.dict")
    args = cli.parse_args()
    os.environ["PATH"] = str(ROOT/"local/bin")+os.pathsep+os.environ.get("PATH", "")
    torch.set_num_threads(2)
    lexicon = read_lexicon(args.dictionary)
    state = torch.load(args.model, map_location="cpu", weights_only=True)
    if state["kind"] != "reading":
        cli.error("Expected a neural acoustic model")
    texts = sorted((args.texts/"synth/cori").glob("06-*--python.lab"))
    if not texts:
        cli.error("Missing chapter-six texts")
    args.output.mkdir()
    cases = []
    for path in texts:
        name = path.name.split("--")[0]
        cases.append(name)
        y = predict(path.read_text(), lexicon, state)[0].numpy()
        write_pcm(y, args.output/(name+".wav"), RATE)
    compare(args.texts, args.output, cases)
