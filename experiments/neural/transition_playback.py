#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze quotation readings before scoring validation pitch changes on actual audio."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import parselmouth
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.fit.dialogue_trials import WORK, passages, VALID, check, masks
from experiments.neural.dialogue_scripts import insert
from experiments.neural.predicted_clock import word_clock
from training.fit.prominence_trials import summarize
from inference.cli import frame_inputs, load_network, read_lexicon, vocoder
from inference.playback.wav import write_pcm
from inference.models.reading_air import texture, blend
from inference.models.vocoder import RATE, STEP


def scripts(work, *, include_train=False):
    parts, records = [], []
    units = json.loads((work/"clause-units.json").read_bytes())
    for name, rows in sorted(units.items()):
        track = int(name.split("-")[0])
        check(dict(id=name, track=track, role="inventory"))
        for part in passages(rows):
            prev = ""
            for _, _, _, _, words, mark, _ in part:
                parts.append((words, mark, prev, track in VALID))
                prev = mark
            records.append((name, part, track in VALID))
    flags = masks(work, parts).numpy()
    start = 0
    for name, part, held in records:
        size = sum(len(row[4]) for row in part)
        q = flags[start:start+size]
        start += size
        if (held or include_train) and np.any(q[1:] != q[:-1]):
            text = " ".join(" ".join(row[4])+row[5] for row in part)
            yield name, part, insert(text, q.tolist()), q


@torch.inference_mode()
def freeze(state, records, folder):
    folder.mkdir()
    net = load_network(state).cuda()
    decoder = vocoder("cuda", state)
    lexicon = read_lexicon(WORK/"hard20/pronunciation.dict")
    for key, (_, _, text, q) in records.items():
        controls = frame_inputs(net, text, lexicon, state)
        x = controls.cuda()
        mel = net(x, torch.ones(x.shape[:2], device="cuda", dtype=torch.bool))[0]
        wave = blend(decoder(mel), texture(net, text, controls, mel))[0]
        if "relative" in state:
            from inference.models.reading_relative import envelope
            gain = envelope(text, controls, state["relative"])
            if gain is not None:
                wave = wave*gain.to(wave.device)
                np.save(folder/(key+".gain.npy"), gain.numpy())
        frames = controls[0].numpy()
        if word_clock(frames)[-1]+1 != len(q):
            raise ValueError("Inconsistent word clock")
        np.save(folder/(key+".npy"), frames)
        write_pcm(wave.cpu().numpy(), folder/(key+".wav"), RATE)


def reading(folder, key, silence):
    frames = np.load(folder/(key+".npy"))
    rate, wave = wavfile.read(folder/(key+".wav"))
    pitch = parselmouth.Sound(wave.astype(float), rate).to_pitch(.01, 85, 420)
    times = (np.arange(len(frames))+.5)*STEP/rate
    idx = np.rint((times-pitch.x1)/pitch.dx).astype(int).clip(0, pitch.n_frames-1)
    hz = pitch.selected_array["frequency"][idx]
    return summarize(word_clock(frames), frames[:, 2] != silence, 1200*np.log2(hz.clip(min=1)/194),
                     hz > 0, 1000*STEP/rate)


def reference(name, part, path, work):
    if int(name.split("-")[0]) not in VALID:
        raise ValueError("Validation only")
    a, b, i, j = part[0][0], part[-1][1], part[0][2], part[-1][3]
    with np.load(work/"control-all"/(name+".npz")) as data:
        ids = data["idx"][a:b]
        hz = data["f0"][a:b]
        labels = data["labels"][ids]
        words = data["onset"][i:j].cumsum()[ids-i]-1
        wave = data["x"][a*160:b*160]
    write_pcm(resample_poly(wave, 441, 320), path, RATE)
    return summarize(words, labels != "#", 1200*np.log2(hz.clip(min=1)/194), hz > 0, 10)


def paired(rows, field, baseline, candidate):
    """Resample whole passages and pool their eligible boundary errors."""
    from collections import defaultdict
    by_clip = defaultdict(list)
    for row in rows:
        if row[field]:
            by_clip[row["key"]].append(abs(row[field][candidate])-abs(row[field][baseline]))
    totals = np.array([[sum(d), len(d)] for d in by_clip.values()])
    if not len(totals):
        raise ValueError("No comparable transitions")
    ids = np.random.default_rng(463).integers(len(totals), size=(10000, len(totals)))
    sums = totals[ids].sum(1)
    interval = np.percentile(sums[:, 0]/sums[:, 1], [2.5, 97.5])
    return int((totals[:, 0] < 0).sum()), len(totals), interval.round(2).tolist()


def score(output, records, models, work):
    rows = []
    for key, (name, part, _, q) in records.items():
        target = reference(name, part, output/(key+".wav"), work)
        data = {model: reading(output/model, key, silence) for model, silence in models.items()}
        for i in np.flatnonzero(q[1:] != q[:-1])+1:
            def jump(x):
                return x[i, 1]-x[i-1, 2]
            def pace(x):
                return 100*np.log(x[i, 0]/x[i-1, 0])
            usable = all(min(x[i, 3], x[i-1, 4]) >= 2 for x in [target, *data.values()])
            rows.append(dict(key=key, index=int(i), enter=bool(q[i]), voiced=usable,
                             pitch={k: jump(x)-jump(target) for k, x in data.items()} if usable else {},
                             pace={k: pace(x)-pace(target) for k, x in data.items()}))
    (output/"errors.json").write_text(json.dumps(rows, indent=2))
    for field in ("pitch", "pace"):
        for name in list(models)[1:]:
            print(field, name, paired(rows, field, next(iter(models)), name))
        for direction in (True, False, None):
            sub = [r for r in rows if r[field] and (direction is None or r["enter"] == direction)]
            values = np.array([[abs(r[field][k]) for k in models] for r in sub])
            print(field, direction, len(sub), values.mean(0).round(2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("folders", nargs="+", type=Path)
    cli.add_argument("--inventory", type=Path, default=WORK)
    args = cli.parse_args()
    torch.set_num_threads(1)
    records = {f"{name}-{part[0][0]}": (name, part, text, q) for name, part, text, q in scripts(args.inventory)}
    models = {}
    if not records or len({p.name for p in args.folders}) != len(args.folders):
        cli.error("Expected validation passages and distinct model names")
    args.output.mkdir()
    (args.output/"scripts.json").write_text(json.dumps({k: v[2] for k, v in records.items()}, indent=2))
    for folder in args.folders:
        state = torch.load(folder/"attention.pt", map_location="cpu", weights_only=True)
        freeze(state, records, args.output/folder.name)
        models[folder.name] = state["vocab"]["#"]
        print("frozen", folder.name, len(records), flush=True)
    score(args.output, records, models, args.inventory)
