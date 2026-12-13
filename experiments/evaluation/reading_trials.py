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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from inference.cli import WORK, predict, read_lexicon
from inference.playback.wav import write_pcm
from inference.models.vocoder import RATE, STEP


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


def transfer(wave, hz, voiced):
    """Compare predicted and rendered pitch at the same clock, without original audio."""
    track = parselmouth.Sound(wave.astype(float), RATE).to_pitch(.01, 85, 420)
    indices = np.rint(track.xs()*RATE/STEP).astype(int).clip(0, len(hz)-1)
    f0 = track.selected_array["frequency"]
    shared = (f0 > 0) & (voiced[indices] > .5)
    if shared.sum() < 2:
        raise ValueError("Insufficient common voiced frames")
    a = 1200*np.log2(hz[indices[shared]]/194)
    b = 1200*np.log2(f0[shared]/194)
    return [float(np.ptp(np.percentile(v, [10, 90]))) for v in (a, b)]+[
        float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else 0.,
        float(np.median(abs(a-b))), float(shared.mean())]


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
    cli.add_argument("--scripts", type=Path, help="Optional alternative punctuation for the same texts")
    cli.add_argument("--dictionary", type=Path, default=WORK/"hard20/pronunciation.dict")
    args = cli.parse_args()
    os.environ["PATH"] = str(ROOT/"local/bin")+os.pathsep+os.environ.get("PATH", "")
    torch.set_num_threads(2)
    lexicon = read_lexicon(args.dictionary)
    state = torch.load(args.model, map_location="cpu", weights_only=True)
    if state["kind"] != "reading":
        cli.error("Expected a neural acoustic model")
    texts = sorted((args.texts/"synth/cori").glob("06-*--python.lab"))
    if args.scripts:
        from inference.frontend.clauses import clauses
        edited = [args.scripts/path.name for path in texts]
        for source, candidate in zip(texts, edited, strict=True):
            if list(clauses(source.read_text(), True)) != list(clauses(candidate.read_text(), True)):
                cli.error(f"Changed words or clause boundaries in {source.name}")
        texts = edited
    if not texts:
        cli.error("Missing chapter-six texts")
    args.output.mkdir()
    cases = []
    traces = {}
    for path in texts:
        name = path.name.split("--")[0]
        cases.append(name)
        trace = {}
        y = predict(path.read_text(), lexicon, state, pitch_trace=trace)[0].numpy()
        traces[name] = transfer(y, **trace)
        write_pcm(y, args.output/(name+".wav"), RATE)
    print("predicted/rendered P90-P10, correlation, error cents, shared fraction",
          np.median(list(traces.values()), axis=0).round(3))
    (args.output/"transfer.json").write_text(json.dumps(traces))
    compare(args.texts, args.output, cases)
