#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure six delivery residuals on matching speaker turns."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.style_targets import WORK, records, original, generated, word_clock, STEP, RATE
from experiments.neural.relative_levels import levels
from inference.models.reading_delivery import SCALES, context, regions, pause_mask


def measures(wave, words, active, hop, rate, size):
    speech = levels(wave, words, active, hop, size)
    power = np.square(wave[:len(words)*hop].astype(float)).reshape(-1, hop).mean(1)
    quiet = pause_mask(active, hop, rate)
    pauses = np.full(size, np.nan)
    for i in np.unique(words[quiet & (words >= 0)]):
        pauses[i] = 10*np.log10(power[quiet & (words == i)].mean()+1e-12)
    center = speech.mean()
    return speech-center, pauses-center


def reference(record, training):
    clock, colour = original(record, training)
    name, group, _, q = record
    a, b = group[0][0], group[-1][1]
    i, j = group[0][2], group[-1][3]
    with np.load(WORK/"dash-joins/control-all"/(name+".npz")) as data:
        idx = data["idx"][a:b]
        words = data["onset"][i:j].cumsum()[idx-i]-1
        active = data["labels"][idx] != "#"
        power = measures(data["x"][a*160:b*160], words, active, 160, 16000, len(q))
    return clock, colour, power


def synthesis(folder, key, vocab, size):
    clock, colour = generated(folder, key, vocab)
    x = np.load(folder/(key+".npy"))
    _, wave = wavfile.read(folder/(key+".wav"))
    power = measures(wave, word_clock(x), x[:, 2] != vocab["#"], STEP, RATE, size)
    return clock, colour, power


def residual(real, pred, a, b):
    r, p = real[0][a:b], pred[0][a:b]
    active = np.minimum(r[:, 3:], p[:, 3:]) >= 2
    cents = (r[:, 1:3]-p[:, 1:3])[active]
    early, late = np.array_split(cents, 2)
    def tilt(source):
        ids, values = source[1]
        x = values[(ids >= a) & (ids < b), 0]
        return np.median(x) if len(x) >= 4 else np.nan
    delta = real[2][1][a:b]-pred[2][1][a:b]
    usable = delta[np.isfinite(delta)]
    return np.array([early.mean() if len(cents) >= 2 else np.nan,
                     late.mean() if len(cents) >= 2 else np.nan,
                     np.log(r[:, 0].sum()/p[:, 0].sum()),
                     tilt(real)-tilt(pred),
                     (real[2][0][a:b]-pred[2][0][a:b]).mean(),
                     usable.mean() if len(usable) else np.nan])


@torch.inference_mode()
def collect(root, models, training, narration=False):
    vocab = torch.load(WORK/"inverted/attention.pt", map_location="cpu", weights_only=True)["vocab"]
    rows = []
    data = records(WORK/"dash-joins", not training)
    if narration:
        from experiments.neural.cadence_data import sample
        excluded = {row[0] for row in data.values()}
        data = {k: r for k, r in sample(False).items() if r[0] not in excluded}
    for key in data:
        for model in models:
            for ext in (".npy", ".wav"):
                if not (root/model/(key+ext)).is_file():
                    raise ValueError(f"Incomplete panel for {key} and {model}")
    for key, record in data.items():
        spans, _ = regions(record[2])
        x = context(spans, True)
        held = hashlib.sha256(record[0].encode()).digest()[0] < 51
        real = reference(record, training)
        readings = [synthesis(root/m, key, vocab, len(record[3])) for m in models]
        # Hold word halves and eligible pause positions fixed across the panel.
        common = np.minimum.reduce([r[0][:, 3:] for r in [real, *readings]])
        real[0][:, 3:] = common
        gaps = np.logical_and.reduce([np.isfinite(r[2][1]) for r in [real, *readings]])
        real[2][1][~gaps] = np.nan
        for i, (a, b, _) in enumerate(spans):
            y = np.stack([residual(real, p, a, b) for p in readings])
            rows.append((key, i, held, x[i], torch.tensor(y/SCALES, dtype=torch.float32)))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--evaluate", nargs="+")
    cli.add_argument("--narration", action="store_true")
    args = cli.parse_args()
    if args.narration and not args.evaluate:
        cli.error("Narration is for evaluation only")
    torch.set_num_threads(1)
    data = collect(args.root, args.evaluate or ["inverted"], not args.evaluate, args.narration)
    torch.save(data, args.root/"delivery.pt")
    y = torch.stack([r[-1] for r in data])
    shared = torch.isfinite(y).all(1)
    print("passages", len({r[0] for r in data}), "counts", shared.sum(0))
    if args.evaluate:
        from experiments.neural.transition_playback import paired
        for i in (4, 5):
            obs = [dict(key=k, error=dict(zip(args.evaluate, (d[:, i]*SCALES[i]).tolist())))
                   for k, _, _, _, d in data if d[:, i].isfinite().all()]
            print(i, [paired(obs, "error", args.evaluate[0], m) for m in args.evaluate[1:]])
    print("MAE", y.masked_fill(~shared[:, None], torch.nan).abs().nanmean(0).numpy()*SCALES)
