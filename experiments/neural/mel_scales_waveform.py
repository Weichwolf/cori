# SPDX-License-Identifier: GPL-3.0-only
"""Fit decoder Mel conditioning and test waveform supervision independently."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from experiments.neural.mel_scales import group_error
from experiments.neural.spectral_clock import average, digest
from experiments.neural.vocos_harmonics import BANDS, amplitude, harmonicity
from inference.cli import load_network, vocoder
from inference.models.reading_mel_scales import DecoderMelScales
from inference.models.vocoder import RATE, SIZE, slaney
from inference.models.vocos_decoder import move_centres


LIMIT = .25
SEEDS = (873, 874)
FORMS = (("frame-mel", False, False), ("hierarchy-mel", True, False),
         ("frame-wave", False, True), ("hierarchy-wave", True, True))


def batch(rows):
    lengths = torch.tensor([len(row[0]) for row in rows], device=rows[0][0].device)
    fields = [pad_sequence(field, batch_first=True) for field in zip(*rows, strict=True)]
    valid = torch.arange(fields[0].size(1), device=lengths.device)[None] < lengths[:, None]
    return (*fields, valid, lengths)


def acoustic(reader, model, pack):
    h, base, specs, keep, words, phones, speech, frames, pitch, voice, valid, lengths = pack
    if model is None:
        mel, word, phone = base.float(), base.float(), base.float()
    else:
        h = h.float()
        probe = reader.mel(h).float()*2-6
        delta, word, phone = model.correction(h, probe, words, phones, speech)
        mel = reader.decode_mel(h+delta, frames, valid, pitch, voice)
    target, word_target, phone_target = specs.float().unbind(2)
    error = mel-target
    native = average(error.abs().mean(-1), keep)
    contour = average((error-error.mean(-1, keepdim=True)).abs().mean(-1), keep)
    hold = average((mel-base.float()).square().mean(-1), speech)
    coarse = group_error(word, word_target, words, keep)+group_error(phone, phone_target, phones, keep)
    return mel, torch.stack((native, contour, hold, coarse))


class Waveform:
    def __init__(self, state):
        self.decoder = vocoder("cuda", state).network.requires_grad_(False)
        self.window = torch.hann_window(SIZE, device="cuda")
        self.bank = slaney().cuda()
        self.hz = torch.fft.rfftfreq(SIZE, 1/RATE, device="cuda")
        self.edges = np.searchsorted(self.hz.cpu().numpy(), BANDS).tolist()

    def measure(self, mel, pitch):
        wave = self.decoder(move_centres(mel).transpose(1, 2))
        magnitude = amplitude(wave, self.window)
        spectrum = (magnitude @ self.bank).clamp_min(1e-5).log()
        f0 = (194*(pitch/5).exp()).clamp(85., 470.)[..., None]
        nearest = (self.hz/f0).round().clamp_min(1.)
        width = (.19*f0).clamp(18., 32.)
        harmonic = torch.exp(-.5*((self.hz-nearest*f0)/width).square())
        balance, _ = harmonicity(magnitude, harmonic, self.edges)
        return spectrum, balance

    def losses(self, mel, pack):
        _, base, specs, keep, _, _, _, _, pitch, voice, _, lengths = pack
        n = int(lengths[0])
        pitch = pitch[:1, :n]
        new, harmonics = self.measure(mel[:1, :n], pitch)
        with torch.no_grad():
            _, anchored = self.measure(base[:1, :n].float(), pitch)
        active = keep[:1, :n].clone()
        active[:, :28] = active[:, -28:] = False
        error = average((new-specs[:1, :n, 0].float()).abs().mean(-1), active)
        drift = average((harmonics-anchored).abs().mean(-1), active & (voice[:1, :n] > 1.))
        return torch.stack((error, drift))


@torch.inference_mode()
def assess(reader, model, renderer, inner):
    results = []
    for clock in inner:
        scores = []
        for pack in clock:
            mel, losses = acoustic(reader, model, pack)
            scores.append(torch.cat((losses, renderer.losses(mel, pack))))
        results.append(torch.stack(scores).mean(0).tolist())
    return results


def train(parent, cache, output, steps, harmonic_weight, mode):
    state = torch.load(parent, weights_only=True, map_location="cpu")
    cache = torch.load(cache, weights_only=True, map_location="cpu")
    if not cache.get("decoder_input") or cache["parent"] != digest(parent):
        raise ValueError("Expected a decoder-input cache for this parent")
    if state.get("vocoder") != "vocos":
        raise ValueError("This comparison requires the same Vocos renderer in every arm")
    reader = load_network(state).cuda().requires_grad_(False)
    renderer = Waveform(state)
    fitting, inner = [], []
    for clock in cache["clocks"]:
        groups = [[tuple(value.cuda() for value in row[2:])
                   for row in clock if row[1] == fold] for fold in (0, 1)]
        fitting.append(groups[0])
        inner.append([batch(groups[1][j:j+4]) for j in range(0, len(groups[1]), 4)])
    output.mkdir(parents=True)
    record = {"base": assess(reader, None, renderer, inner), "fits": {},
              "harmonic_weight": harmonic_weight}
    print("parent", record["base"], flush=True)
    for name, hierarchy, use_wave in FORMS:
        if mode is not None and name != mode:
            continue
        for seed in SEEDS:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = DecoderMelScales(state["width"], 96, state["vocab"]["#"], hierarchy, LIMIT).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=.0005, fused=True)
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            marks = {}
            best = float("inf")
            for step in range(1, steps+1):
                group = fitting[step%2]
                pack = batch([group[i] for i in rng.integers(0, len(group), 4)])
                model.train()
                mel, (frame, envelope, hold, coarse) = acoustic(reader, model, pack)
                loss = frame+.25*envelope+.12*hold+.15*coarse
                if use_wave and step%3 == 0:
                    wave_error, harmonic_drift = renderer.losses(mel, pack)
                    loss = loss+.4*wave_error+harmonic_weight*harmonic_drift
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                if step not in (40, 90, steps):
                    continue
                scores = assess(reader, model.eval(), renderer, inner)
                marks[step] = scores
                metric = sum(s[0]+.4*s[4]+.35*s[5] for s in scores)/len(scores)
                if not math.isfinite(metric):
                    raise ValueError("Nonfinite inner selection score")
                print(name, seed, step, scores, flush=True)
                if metric < best:
                    best = metric
                    config = dict(width=96, hierarchic=hierarchy, limit=LIMIT, seed=seed, step=step,
                                  weights={k: v.cpu().clone() for k, v in model.state_dict().items()})
            label = f"{name}-{seed}"
            torch.save(dict(state, decoder_mel_scales=config), output/(label+".pt"))
            record["fits"][label] = dict(scores=marks, selected=config["step"], metric=best,
                                          seconds=time.monotonic()-start,
                                          parameters=sum(p.numel() for p in model.parameters()),
                                          peak_mib=torch.cuda.max_memory_allocated()//2**20)
    (output/"training.json").write_text(json.dumps(record, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--steps", type=int, default=180)
    cli.add_argument("--harmonic-weight", type=float, default=.35)
    cli.add_argument("--mode", choices=[name for name, _, _ in FORMS])
    args = cli.parse_args()
    if args.steps < 1:
        cli.error("Expected a positive number of updates")
    if not math.isfinite(args.harmonic_weight) or args.harmonic_weight < 0:
        cli.error("Expected a finite, nonnegative harmonic weight")
    torch.set_num_threads(1)
    train(args.parent, args.cache, args.output, args.steps, args.harmonic_weight, args.mode)
