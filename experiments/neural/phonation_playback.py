#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Text-only whisper cue tests for the frozen neural reader and spectral probes."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.phonation_data import WORK, VOWELS, RATE, STEP, periodicity
from experiments.neural.transition_playback import word_clock, frame_inputs, load_network, read_lexicon, vocoder, blend, texture
from experiments.evaluation.modern_readings import ROOT, novel
from inference.playback.wav import write_pcm
from inference.models.reading_relative import envelope
from inference.models.reading_phonation import Phonation, change, indicated, Aspiration, aspirate


def ensemble(path, device):
    config = torch.load(path, map_location="cpu", weights_only=True)
    if "aspiration" in config:
        net = Aspiration(config["width"])
        net.load_state_dict(config["aspiration"])
        return net.eval().to(device)
    models = []
    for state in config["states"]:
        model = Phonation(config["width"], config["bins"])
        model.load_state_dict(state)
        models.append(model.eval().to(device))
    return models


def statistics(audio, ids):
    half = round(RATE*.02)
    centres = (ids*STEP).clamp(half, audio.numel()-half)
    windows = audio[centres[:, None]+torch.arange(-half, half, device=audio.device)]
    p = periodicity(windows, RATE)
    return [float(p.mean()), float(p.median()), float(10*windows.square().mean().log10())]


@torch.inference_mode()
def run(cases, folder, paths, amounts, device):
    parent = WORK/"paragraph/32/attention.pt"
    state = torch.load(parent, map_location="cpu", weights_only=True)
    net = load_network(state).to(device)
    lexicon = read_lexicon(WORK/"hard20/pronunciation.dict")
    decoder = vocoder(device, state)
    vowels = [i for p, i in state["vocab"].items() if p[0] in VOWELS]
    probes = dict(base=([], 0, ""))
    for path in paths:
        models = ensemble(path, device)
        for amount in amounts:
            probes[f"{path.stem}-{amount:g}"] = (models, amount, hashlib.sha256(path.read_bytes()).hexdigest())
    base = hashlib.sha256(parent.read_bytes()).hexdigest()
    reports = {}
    for mode, (_, amount, digest) in probes.items():
        (folder/mode).mkdir(parents=True)
        key = hashlib.sha256(f"{base}:{digest}:{amount}".encode()).hexdigest()
        reports[mode] = dict(sha256=key, cases={})
    for name, text in cases:
        frames = frame_inputs(net, text, lexicon, state)
        x = frames.to(device)
        mel, _, f0, voiced, _ = net(x, torch.ones(x.shape[:2], device=device, dtype=torch.bool))
        pitch = torch.stack((f0, voiced.sigmoid()), -1)
        gain = envelope(text, frames, state["relative"])
        clock = word_clock(frames[0].numpy())
        cue = np.array(indicated(text))
        if clock[-1]+1 != len(cue):
            raise ValueError("Inconsistent text clock")
        active = (clock >= 0) & cue[clock] & (frames[0,:,2].numpy() != state["vocab"]["#"])
        ids = np.flatnonzero(active & np.isin(frames[0,:,2].numpy(), vowels))
        if len(ids) == 0:
            raise ValueError("Missing indicated vowels")
        mask = torch.tensor(active, device=device)[None]
        for mode, (models, amount, _) in probes.items():
            air = isinstance(models, Aspiration)
            out = change(mel, pitch, models, mask, amount) if models and not air else mel
            wave = blend(decoder(out), texture(net, text, frames, out))[0]
            if air:
                wave = aspirate(models, text, mel, pitch, mask, wave[None], amount)[0]
            if gain is not None:
                wave = wave*gain.to(device)
            scores = statistics(wave, torch.tensor(ids, device=device))
            write_pcm(wave.cpu().numpy(), folder/mode/(name+".wav"), RATE)
            reports[mode]["cases"][name] = dict(text=text, scores=scores)
    for mode, report in reports.items():
        (folder/mode/"report.json").write_text(json.dumps(report, indent=2))
        print(mode, np.mean([r["scores"] for r in report["cases"].values()], 0).round(3))


def compare_book(folder, records, modes):
    """Read the held waveform only after completing every text-only render."""
    from experiments.evaluation.listening_pairs import normalize
    from experiments.neural.transition_playback import reference
    work = WORK/"dash-joins"
    for name, part, text, _ in records:
        key = f"{name}-{part[0][0]}.wav"
        reference(name, part, folder/key, work)
        with np.load(work/"control-all"/(name+".npz")) as data:
            a, b, i, j = part[0][0], part[-1][1], part[0][2], part[-1][3]
            ids = data["idx"][a:b]
            words = data["onset"][i:j].cumsum()[ids-i]-1
            mask = np.array(indicated(text))[words] & np.array([p[0] in VOWELS for p in data["labels"][ids]])
            wave = data["x"][a*160:b*160]
            centres = (np.flatnonzero(mask)*160+80).clip(320, len(wave)-320)
            windows = wave[centres[:,None]+np.arange(-320,320)]
            p = periodicity(torch.from_numpy(windows), 16000)
            print(name, len(p), float(p.mean()), float(p.median()))
        waves = [normalize(folder/mode/key) for mode in ["", *modes]]
        output = np.concatenate([np.r_[w[:round(RATE*3.4)], np.zeros(7000)] for w in waves])
        write_pcm(output, folder/("matched-"+key), RATE)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("models", nargs="+", type=Path)
    cli.add_argument("--amounts", type=float, nargs="+", default=[.5, 1])
    cli.add_argument("--book", action="store_true")
    cli.add_argument("--prompts", type=Path, default=ROOT/"experiments/protocols/modern-phonation.json")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.book:
        from experiments.neural.transition_playback import scripts
        records = [r for r in scripts(WORK/"dash-joins") if any(indicated(r[2]))]
        cases = [(f"{name}-{part[0][0]}", text) for name, part, text, _ in records]
    else:
        cases = json.loads(args.prompts.read_bytes())["cases"]
        novel(cases, WORK/"dash-joins/four-books/clips.json")
    run(cases, args.folder, args.models, args.amounts, "cuda" if torch.cuda.is_available() else "cpu")
    if args.book:
        modes = ["base"]+[f"{m.stem}-{a:g}" for m in args.models for a in args.amounts]
        compare_book(args.folder, records, modes)
