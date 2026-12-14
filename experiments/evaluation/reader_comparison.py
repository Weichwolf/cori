# SPDX-License-Identifier: GPL-3.0-only
"""Compare independent book readings on shared clocks, pitch and auditory bands."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from experiments.evaluation.opening_pauses import aligned, spans, verified_render
from experiments.neural.reader_comparison import READERS
from inference.models.reading_dialogue import quoted


def controls(root, data):
    if tuple(verified_render(root, data)) != READERS:
        raise ValueError("Expected five readers in order")
    changed = []
    for key in data:
        x = [np.load(root/name/(key+".npy")) for name in READERS]
        gain = [np.load(root/name/(key+".gain.npy")) for name in READERS]
        for i in range(1, len(x)):
            if not np.array_equal(gain[0], gain[i]):
                raise ValueError(f"Gain changed in {key}")
            a, b = x[i-1], x[i]
            if a.shape != b.shape or not np.array_equal(a[:, :-3], b[:, :-3]) or not np.array_equal(
                    a[:, -2:], b[:, -2:]):
                raise ValueError(f"Phone clock changed in {key}")
            if i in (1, 3) and not np.array_equal(a, b):
                raise ValueError(f"Controls changed across decoders in {key}")
        if not np.array_equal(x[3], x[4]):
            changed.append(key)
    return changed


def profile(x):
    """Unit-sum compressed power in 32 triangular ERB-rate bands at 16 kHz."""
    if len(x) < 400:
        x = np.pad(x, (0, 400-len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
    spectrum = np.abs(np.fft.rfft(frames*np.hanning(400), 512))**2
    bins = np.fft.rfftfreq(512, 1/16000)
    erb = np.log1p(.00437*bins)
    edges = np.linspace(np.log1p(.00437*100), np.log1p(.00437*7500), 34)
    weights = np.maximum(0, 1-abs(erb[None]-edges[1:-1, None])/(edges[1]-edges[0]))
    power = (weights@spectrum.mean(0))**.3
    if power.sum() <= 0:
        raise ValueError("Empty word spectrum")
    return power/power.sum()


def profiles(pcm, rate, times):
    signal = resample_poly(pcm.astype(float), 16000, rate)
    return np.stack([profile(signal[round(16000*a):round(16000*b)]) for a, b in times])


def compare(folder, *, whisper=False):
    root, scored = folder/"frozen", folder/"scored"
    data = json.loads((root/"text.json").read_bytes())
    changed = controls(root, data)
    print("Carry pitch controls differ", len(changed), changed)
    scores = json.loads((scored/"scores.json").read_bytes())
    ranges = json.loads((scored/"reference-ranges.json").read_bytes())
    if tuple(scores["models"]) != READERS:
        raise ValueError("Mismatched score order")
    if whisper:
        counts = np.sum([row["voiced"] for row in scores["results"]], 0)
        print("Whisper control only, voiced points incl reference", counts)
        return []
    natural = {}
    records = []
    for row in scores["results"]:
        key = row["key"]
        _, _, text, words = data[key]
        labels, pcm, sr = aligned(scored, key, words, ranges[key]["start"])
        reference = profiles(pcm, sr, [(a, b) for a, b, _ in labels])
        errors = []
        for name in READERS:
            ids, active, pcm, sr, hop = spans(root/name, key, 1)
            parts = [np.flatnonzero(active & (ids == i)) for i in range(len(words))]
            pred = profiles(pcm, sr, [(v[0]*hop, (v[-1]+1)*hop) for v in parts])
            errors.append(.5*abs(pred-reference).sum(1))
        for word, p, e in zip(words, reference, np.array(errors).T, strict=True):
            natural.setdefault(word, []).append((key, p, e))
        if not row["pitch"][0] or not row["harmonicity"][0]:
            raise ValueError(f"No shared pitch or HNR support in {key}")
        metrics = {field: np.mean(row[field], 1) for field in ("mel", "pitch", "level", "mel_shape")}
        hn = np.array(row["harmonicity"])
        metrics["hnr"] = abs(hn[1:]-hn[0]).mean(1)
        metrics["bands"] = np.mean(errors, 1)
        records.append(dict(key=key, dialogue=any(quoted(text)[0]), changed=key in changed,
                            **{k: v.tolist() for k, v in metrics.items()}))
    repeats = [[.5*abs(a-b).sum(), *((x+y)/2)] for group in natural.values()
               for i, (k, a, x) in enumerate(group) for h, b, y in group[:i] if k != h]
    if repeats:
        print("Cross-passage pairs, natural and matched errors", len(repeats),
              np.mean(repeats, axis=0).round(4))
    (scored/"comparison.json").write_text(json.dumps(records, indent=2, allow_nan=False))
    return records


def summary(records):
    for label, subset in (("all", records), ("narration", [r for r in records if not r["dialogue"]]),
                          ("dialogue", [r for r in records if r["dialogue"]]),
                          ("changed", [r for r in records if r["changed"]])):
        if not subset:
            continue
        print(label, len(subset))
        draws = np.random.default_rng(1311).integers(len(subset), size=(10000, len(subset)))
        for field in ("mel", "pitch", "level", "mel_shape", "hnr", "bands"):
            values = np.array([r[field] for r in subset])
            print(field, values.mean(0).round(4))
            if label in ("all", "changed"):
                delta = values[:, [1, 2, 3, 3, 4]]-values[:, [0, 0, 0, 1, 3]]
                ci = np.quantile(delta[draws].mean(1), [.025, .975], axis=0)
                print("paired", np.vstack((delta.mean(0), ci)).round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    root = parser.parse_args().folder
    compare(root, whisper=True)
    pooled = []
    results = []
    for edition in ("moving-pictures", "secret-agent", "seacole"):
        print(edition)
        rows = compare(root/edition)
        for field in ("mel", "pitch", "hnr", "bands"):
            print(field, np.mean([r[field] for r in rows], 0).round(4))
        pooled.extend(rows)
        results.extend(json.loads((root/edition/"scored/scores.json").read_bytes())["results"])
    for field in ("mel", "pitch", "duration"):
        values = np.concatenate([row[field] for row in results], axis=1)
        print("Pooled median", field, values.shape[1], np.median(values, axis=1).round(3))
    summary(pooled)
