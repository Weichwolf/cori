# SPDX-License-Identifier: GPL-3.0-only
"""Summarize matched VITS readings on common words and paired passages."""

import argparse
from bisect import bisect_right
from collections import Counter
import csv
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.signal import resample_poly

from experiments.evaluation.compare_book import audio, slice_audio, spectral_measure
from inference.frontend.text import VOWELS
from training.corpus.alignment_io import read_tier


class Passage(NamedTuple):
    words: list
    pitch_error: np.ndarray
    pitch_movement_error: np.ndarray
    harmonic_error: np.ndarray
    word_seconds: np.ndarray


def phone_regions(events, phones):
    """Locate nonrepeating detector events on the forced phone clock."""
    regions = Counter()
    starts = [start for start, _, _ in phones]
    for event in events:
        if event["repeats_at_voice_period"]:
            regions["periodic"] += 1
            continue
        time = event["time_seconds"]
        index = bisect_right(starts, time)-1
        if index < 0 or time >= phones[index][1]:
            regions["outside phone"] += 1
            continue
        start, end, label = phones[index]
        label = label.lstrip("ˈˌ")
        if label in ("", "sil", "sp", "spn", "#") or label.startswith("<"):
            region = "pause"
        elif label[0] not in VOWELS:
            region = "consonant"
        else:
            region = "vowel interior" if min(time-start, end-time) >= .020 else "vowel edge"
        regions[region] += 1
    return regions


def comparable_words(rows, models, key, clips):
    from experiments.neural.vocoder_resolution import hnr

    names = ("original", *models)
    signals = [audio(clips/f"{key}--{name}.wav") for name in names]
    shared = set.intersection(*(set(rows[key, model]) for model in models))
    matched, spans, pitch, movement = [], [], [], []
    for index in sorted(shared):
        word = [rows[key, model][index] for model in models]
        intervals = [[float(word[0][f"original_{edge}"]) for edge in ("start", "end")],
                     *[[float(row[f"generated_{edge}"]) for edge in ("start", "end")] for row in word]]
        f0 = np.stack([spectral_measure(slice_audio(y, start, end))[1]
                       for y, (start, end) in zip(signals, intervals, strict=True)])
        voiced = np.isfinite(f0).all(0)
        error = 1200*np.log2(f0[1:]/f0[:1])
        pitch.append(error[:, voiced])
        moving = voiced[3:] & voiced[:-3]
        movement.append(abs((error[:, 3:]-error[:, :-3])[:, moving]))
        matched.append(word)
        spans.append(intervals)
    if not matched:
        raise ValueError(f"No common aligned words in {key}")
    spans = np.asarray(spans).transpose(1, 0, 2)
    points = spans[..., 0, None]+np.diff(spans, axis=-1)*np.array([.1, .3, .5, .7, .9])
    harmonicity = np.stack([hnr(resample_poly(y, 1, 2), t.ravel())
                            for y, t in zip(signals, points, strict=True)])
    strong = (harmonicity[0] >= 10) & np.isfinite(harmonicity).all(0)
    harmonic = abs(harmonicity[1:, strong]-harmonicity[:1, strong])
    return Passage(matched, np.concatenate(pitch, axis=1), np.concatenate(movement, axis=1),
                   harmonic, np.diff(spans, axis=-1).sum(axis=(1, 2)))


def metrics(parts, cases, models, pairs, seed):
    selected = [(case, part) for case, part in zip(cases, parts, strict=True) if part.shape[1]]
    if not selected:
        raise ValueError("No comparable observations for this metric")
    cases, parts = zip(*selected, strict=True)
    pooled = np.concatenate(parts, axis=1)
    means = np.stack([values.mean(axis=1) for values in parts])
    deltas = np.stack([means[:, models.index(b)]-means[:, models.index(a)] for a, b in pairs], axis=1)
    average = deltas.mean(axis=1, keepdims=True)
    deltas = np.concatenate((deltas, average), axis=1)
    draws = np.random.default_rng(seed).integers(len(cases), size=(10000, len(cases)))
    intervals = np.quantile(deltas[draws].mean(axis=1), [.025, .975], axis=0).T
    return dict(points=pooled.shape[1], median=np.median(pooled, axis=1).tolist(),
                p90=np.percentile(pooled, 90, axis=1).tolist(),
                contrasts=dict(zip([f"{b} vs {a}" for a, b in pairs]+["pair average"],
                                   np.column_stack((deltas.mean(axis=0), intervals)).tolist(), strict=True)),
                passage_deltas=dict(zip(cases, deltas.tolist(), strict=True)))


def report(panel, pairs, seed):
    aligned = panel/"aligned"
    result = aligned/"result"
    models = list(json.loads((panel/"frozen/frozen.json").read_bytes())["models"])
    if len({tuple(pair) for pair in pairs}) != len(pairs) or any(a == b or a not in models or b not in models
                                                              for a, b in pairs):
        raise ValueError("Expected distinct, available readers in each matched comparison")
    aggregate = json.loads((result/"aggregate.json").read_bytes())
    details = json.loads((result/"comparison.json").read_bytes())
    rows = {}
    with (result/"words.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            rows.setdefault((row["case"], row["variant"]), {})[int(row["index"])] = row
    cases = sorted({key for key, _ in rows})
    outcomes = [comparable_words(rows, models, key, panel/"alignment-input/clips") for key in cases]
    pitch = [outcome.pitch_error for outcome in outcomes]
    centered = [abs(x-np.median(x, axis=1, keepdims=True)) if x.shape[1] else x for x in pitch]
    measures = dict(f0=[abs(x) for x in pitch], centered_f0=centered,
                    pitch_movement=[outcome.pitch_movement_error for outcome in outcomes],
                    hnr=[outcome.harmonic_error for outcome in outcomes])
    for key in ("spectral_distance_db", "duration_difference_ms"):
        measures[key] = [np.asarray([[abs(float(row[key])) for row in word] for word in outcome.words]).T
                         for outcome in outcomes]
    statistics = {label: metrics(values, cases, models, pairs, seed) for label, values in measures.items()}
    totals = np.sum([outcome.word_seconds for outcome in outcomes], axis=0)
    regions = {model: Counter() for model in ("original", *models)}
    totals_flags = Counter()
    for key in cases:
        for model in ("original", *models):
            if model == "original":
                events = details[f"{key}--{models[0]}"]["isolated_impulses"]["original"]
            else:
                events = details[f"{key}--{model}"]["isolated_impulses"]["generated"]
            phones = read_tier(aligned/"grids"/f"{key}--{model}.TextGrid", "phones")
            regions[model].update(phone_regions(events, phones))
            totals_flags[model] += len(events)
    return dict(models=models, passages=cases, common_words=sum(len(outcome.words) for outcome in outcomes),
                voiced_coverage=[aggregate[model]["voiced_coverage"] for model in models],
                word_time_ratio=(totals[1:]/totals[0]).tolist(), flags=dict(totals_flags),
                flag_regions={name: dict(value) for name, value in regions.items()}, metrics=statistics)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--pair", nargs=2, action="append", metavar=("BASELINE", "CANDIDATE"), required=True)
    cli.add_argument("--seed", type=int, default=10411042)
    args = cli.parse_args()
    result = report(args.panel, args.pair, args.seed)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(args.panel.name, len(result["passages"]), "passages", result["common_words"], "words", flush=True)
