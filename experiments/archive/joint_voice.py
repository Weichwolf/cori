#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Reproduce wave, loop, patch and MIDI ablations from the trained dynamics bank."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from experiments.archive.book_cases import audit_bank
from training.corpus.corpus_split import EXCLUDED
from experiments.archive.fit_pcm import export
from experiments.archive.long_sustains import build as extend
from experiments.archive.speech import read_voice

PHASE = dict(phase_weight=45, phase_balance=2, mixed_phase=True, phase_motion=5,
             phase_harmonics=55, phase_chain_frames=24, phase_protect=True)
SMOOTH = dict(pitch_feedback=1.7, pitch_strength=.65, register_gain=1., register_target=1.45,
              register_weight=.32, glide_ms=0, sustain_pitch_weight=1.2,
              turn_smoothing=10, wheel_damping=1)
RESTRAINED = dict(pitch_feedback=1.2, pitch_strength=.68, register_gain=1., register_target=1.3,
                  register_weight=.28, glide_ms=1, sustain_pitch_weight=1.2,
                  turn_smoothing=18, wheel_damping=3, wheel_inertia=8, phase_balance=8)
TIMED = ("articulate", "localgate", "cadence")
JOINT = ("combined", "full", "smooth", "restrained", "distinct", *TIMED)
MODES = ("phase", "filtered", "shaped", "longer", *JOINT)


def configure(directory, mode, settings, stress=None):
    manifest = directory/'bank.json'
    phrase = directory/"phrase-model.json"
    data = json.loads(manifest.read_bytes())
    model = json.loads(phrase.read_bytes())
    if mode in JOINT or mode == "filtered":
        cutoff, resonance, depth = json.loads(settings.read_bytes())["V"]["controls"]
        if any(type(v) is not int or not 0 <= v <= 127 for v in (cutoff, resonance, depth)):
            raise ValueError("Invalid patch control")
        if depth:
            data.update(parallel_bp12=[cutoff, resonance])
            model.update(balance_family="V", balance_depth=depth)
    if mode in JOINT or mode == "phase":
        model.update(PHASE)
    if mode == "smooth":
        model.update(SMOOTH)
    if mode == "restrained":
        model.update(RESTRAINED)
    if mode in TIMED or mode == "distinct":
        model.update(repeat_cost=9)
    if mode in TIMED:
        learned = json.loads(stress.read_bytes())
        model.update({k: learned[k] for k in ("stress_clock", "stress_clock_tracks")})
    if mode in ("localgate", "cadence"):
        if mode == "localgate":
            model.update(final_vowel_weight=.75)
        else:
            model.update(final_gate_weight=.30)
        model.update(local_gate_weight=1, wheel_damping=.4, turn_smoothing=3,
                     wheel_inertia=1.2, phase_balance=6)
    for path, value in ((manifest, data), (phrase, model)):
        path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def build(mode, source, output, corpus=None, profile=None, settings=None, stress=None):
    if mode not in MODES:
        raise ValueError("Unknown ablation")
    if mode in TIMED and not stress:
        raise ValueError("Missing stress clock")
    extended = mode == "longer" or (mode in JOINT and mode != "combined")
    shaped = mode in JOINT or mode == "shaped"
    if (extended and not corpus) or (shaped and not profile) or (
            (mode in JOINT or mode == "filtered") and not settings):
        raise ValueError("Missing corpus, gain profile or patch settings for this mode")
    audit_bank(source, read_voice(source), EXCLUDED)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as temp:
        tmp = Path(temp)
        if extended:
            extend(corpus, source, tmp/"longer")
            source = tmp/"longer"
        if shaped:
            export(source, profile, tmp/"voice", 1.)
        else:
            shutil.copytree(source, tmp/"voice")
        if mode not in ("shaped", "longer"):
            configure(tmp/"voice", mode, settings, stress)
        print(audit_bank(tmp/"voice", read_voice(tmp/"voice"), EXCLUDED))
        (tmp/"voice").rename(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=MODES)
    for name in ("source", "output"):
        cli.add_argument(name, type=Path)
    for name in ("corpus", "profile", "settings", "stress"):
        cli.add_argument("--"+name, type=Path)
    build(**vars(cli.parse_args()))
