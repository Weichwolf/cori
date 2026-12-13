#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Check identical input texts, serialized replay, joins and prosody across ablations."""

import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from experiments.archive.book_cases import audit_bank
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.intonation import mix_bent
from experiments.archive.long_sustains import repeats
from experiments.archive.measure_joins import transitions
from experiments.archive.measure_periods import probe
from experiments.archive.measure_wire import measure
from experiments.archive.midi_speech import performance
from experiments.archive.playback_contract import playback_patch
from experiments.archive.speech import direct_render, pcm_file, PRELUDE, read_voice


def inputs(run):
    return {path.stem: ((run/"synth/cori"/f"{path.stem}--python.lab").read_text(),
                        sha256((run/"clips"/f"{path.stem}--original.wav").read_bytes()).hexdigest())
            for path in sorted(run.glob("*.mid"))}


def boundary_flags(events, impulses):
    """Identify nonperiodic transients close to a rendered sample edge."""
    edges = [event["at"]+offset for event in events for offset in (0,event["frames"])]
    return [item["time_seconds"] for item in impulses if not item["repeats_at_voice_period"]
            and any(abs(edge-item["time_seconds"]*RATE)<=.002*RATE for edge in edges)]


def summarize(directory, run):
    voice = read_voice(directory)
    bank = playback_patch(voice)
    units = {u["file"]: u for u in voice["units"]}
    midi = sorted(run.glob("*.mid"))
    wire = measure(voice, midi)
    if wire["early_releases"] or wire["messages"]["above_half_ms"]:
        raise ValueError(f"Incomplete notes or congested MIDI for {directory}")
    result = run/"audit/result"
    metrics = json.loads((result/"aggregate.json").read_bytes())["python"]
    per_case = json.loads((result/"comparison.json").read_bytes())
    if set(per_case) != {p.stem+"--python" for p in midi}:
        raise ValueError("Incomplete alignment")
    flags = sum(not p["repeats_at_voice_period"] for item in per_case.values()
                for p in item["isolated_impulses"]["generated"])
    joins, curvature = [], []
    near_edges = {}
    peak, saturated, repeated = 0, 0, 0

    @lru_cache(maxsize=256)
    def load(name):
        return pcm_file(directory, name, raw=True)

    with TemporaryDirectory(dir=run) as tmp:
        for path in midi:
            saved = run/"clips"/f"{path.stem}--python.wav"
            score = performance(path, bank, PRELUDE)
            impulses = per_case[path.stem+"--python"]["isolated_impulses"]["generated"]
            if times := boundary_flags(score["events"], impulses):
                near_edges[path.stem] = times
            last = {}
            for event in score["events"]:
                key, at = event["file"], event["at"]
                if key in last and at-last[key] < .6*RATE:
                    repeated += 1
                last[key] = at
            fresh = Path(tmp)/"replay.wav"
            direct_render(directory, score, fresh, -1)
            if fresh.read_bytes() != saved.read_bytes():
                raise ValueError(f"Replay changed for {path}")
            raw = mix_bent(score, load)
            peak = max(peak, int(np.abs(raw).max()))
            saturated += int(np.count_nonzero(abs(raw) > 32767))
            rate, pcm = wavfile.read(saved)
            if rate != RATE:
                raise ValueError("Unexpected replay rate")
            for t, _, kind, _, _ in transitions(score, units):
                if kind == "join" and (pair := probe(pcm, t)):
                    joins.append(pair)
            # Uniform 4 ms sampling of the actual MIDI wheel including DIN delays.
            clock = np.arange(0, len(raw), round(.004*RATE))
            times, values = np.array([(0, 0), *score["wheel"]]).T
            bends = values[np.searchsorted(times, clock, side="right")-1]
            curvature.extend(abs(np.diff(bends, n=2))*score["bend_range"]*100/8192)

    corr, level = np.asarray(joins).T
    fields = ("median_mel_spectral_distance_db", "median_voiced_pitch_error_cents",
              "median_absolute_word_duration_error_ms", "p90_absolute_word_duration_error_ms",
              "voiced_coverage", "gaps_extended_by_over_35ms", "new_gaps_over_35ms",
              "median_absolute_word_window_level_error_db", "word_melody")
    return dict(short_retriggers=repeated, measures={k: metrics[k] for k in fields},
                wire=wire, storage=audit_bank(directory, voice, EXCLUDED),
                loops=repeats(bank, midi), flags=flags, pre_normalization_peak=peak,
                boundary_flags=near_edges, over_full_scale_frames=saturated, joins=len(joins),
                periodicity=round(float(np.median(corr)), 4),
                weak_joins=int(np.count_nonzero(corr < .65)),
                median_abs_centre_db=round(float(np.median(abs(level))), 3),
                wheel_second_difference_p95=round(float(np.percentile(curvature, 95)), 3))


def compare(cases):
    reference = inputs(cases[0][1])
    if not reference or any(inputs(run) != reference for _, run in cases[1:]):
        raise ValueError("Expected identical cases, texts and recordings")
    if len({bank.name for bank, _ in cases}) != len(cases):
        raise ValueError("Duplicate bank label")
    return {bank.name: summarize(bank, run) for bank, run in cases}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", type=Path, action="append", nargs=2, required=True, metavar=("BANK", "RUN"))
    print(json.dumps(compare(cli.parse_args().case), indent=2, allow_nan=False))
