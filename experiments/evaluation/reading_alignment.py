#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Score completed development renders at the common historical analysis rate."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.corpus.alignment_io import RATE
from training.corpus.realign_book import realign


def prepare(texts, renders, output):
    labels = sorted((texts/"synth/cori").glob("06-*--python.lab"))
    if not labels:
        raise ValueError("Missing chapter-six transcripts")
    clips = output/"clips"
    scripts = output/"synth/cori"
    clips.mkdir(parents=True)
    scripts.mkdir(parents=True)
    for label in labels:
        name = label.name.split("--")[0]
        shutil.copyfile(label, scripts/label.name)
        for variant, folder in renders.items():
            rate, wave = wavfile.read(folder/(name+".wav"))
            if rate*2 != RATE or wave.ndim != 1 or wave.dtype != np.int16:
                raise ValueError("Expected mono 22.05 kHz PCM16")
            samples = resample_poly(wave.astype(float), 2, 1)
            wavfile.write(clips/f"{name}--{variant}.wav", RATE,
                          np.rint(samples).clip(-32768, 32767).astype("<i2"))
    for label in labels:
        file = label.name.replace("--python.lab", "--original.wav")
        shutil.copyfile(texts/"clips"/file, clips/file)


def gap_summary(result, variants):
    """Paired passage bootstrap of pooled absolute gap errors against the first render."""
    data = {name:{} for name in variants}
    with (result/"words.csv").open() as file:
        for row in csv.DictReader(file):
            if row["gap_difference_ms"]:
                key = row["case"], row["index"], row["word"]
                data[row["variant"]][key] = float(row["gap_difference_ms"])
    common = sorted(set.intersection(*(set(items) for items in data.values())))
    if not common:
        raise ValueError("No paired word gaps")
    cases = sorted({key[0] for key in common})
    count = np.array([sum(key[0] == c for key in common) for c in cases])
    samples = np.random.default_rng(320).integers(len(cases), size=(10000, len(cases)))
    summary = {}
    baseline = None
    for name, items in data.items():
        total = np.array([sum(abs(items[key]) for key in common if key[0] == c) for c in cases])
        score = total[samples].sum(1)/count[samples].sum(1)
        if baseline is None:
            baseline = score
        summary[name] = dict(boundaries=len(common), mae_ms=float(total.sum()/len(common)),
                             shortened_over_35ms=sum(items[key] < -35 for key in common),
                             change_interval_ms=np.percentile(score-baseline, [2.5, 97.5]).tolist())
    (result/"paired-gaps.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("models", type=Path)
    cli.add_argument("renders", nargs="+", type=Path)
    w = ROOT/"local/cori-speech"
    cli.add_argument("--texts", type=Path, default=w/"hard20-wide")
    cli.add_argument("--dictionary", type=Path, default=w/"hard20/pronunciation.dict")
    args = cli.parse_args()
    runs = {folder.name:folder for folder in args.renders}
    if len(runs) != len(args.renders) or any("--" in k or k == "original" for k in runs):
        cli.error("Expected distinct render folder names")
    prepare(args.texts, runs, args.output)
    realign([args.output], args.dictionary, args.output/"audit", args.models, {"reuss":"royce"})
    gap_summary(args.output/"audit/result", runs)
