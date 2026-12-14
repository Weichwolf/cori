# SPDX-License-Identifier: GPL-3.0-only
"""Fit smooth Vocos magnitude corrections on the frozen text clock."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from experiments.neural.spectral_clock import digest
from experiments.neural.vocos_pitch_matched import Waveform, centered_mel, move_centres
from inference.models.vocoder import RATE, SIZE, STEP


def basis():
    """Interpolate eight log-frequency gains, tapering above the measured range."""
    frequencies = torch.fft.rfftfreq(SIZE, 1/RATE)
    knots = torch.tensor([0., 250., 500., 900., 1500., 2500., 4200., 7000., 8500.])
    index = torch.searchsorted(knots, frequencies).clamp(1, len(knots)-1)
    alpha = ((frequencies-knots[index-1])/(knots[index]-knots[index-1])).clamp(max=1)
    eye = torch.eye(len(knots))[:, :-1]
    return torch.lerp(eye[index-1], eye[index], alpha[:, None])


class Correction(nn.Module):
    def __init__(self, head, adaptive):
        super().__init__()
        self.head = head.requires_grad_(False)
        self.register_buffer("bands", basis())
        self.gain = nn.Linear(head.in_features, self.bands.shape[1])
        nn.init.zeros_(self.gain.weight)
        nn.init.zeros_(self.gain.bias)
        self.gain.weight.requires_grad_(adaptive)

    def forward(self, hidden):
        mag, phase = self.head(hidden).chunk(2, -1)
        delta = self.gain(hidden) @ self.bands.T
        return mag+delta, phase, delta

    @torch.no_grad()
    def merged(self):
        state = {}
        for key, val in self.head.state_dict().items():
            result = val.clone()
            result[:len(self.bands)] += self.bands @ getattr(self.gain, key)
            state[key] = result.cpu()
        return state


@torch.no_grad()
def encode(renderer, rows):
    encoded = []
    for _, _, mel, raw, _, keep, _, voice in rows:
        hidden = renderer.decoder.backbone(move_centres(mel[None].float().cuda()).transpose(1, 2))[0]
        encoded.append((hidden, raw.float().cuda(), keep.cuda(), voice.cuda() > 1))
    return encoded


def pack(rows):
    return tuple(pad_sequence(column, batch_first=True) for column in zip(*rows, strict=True))


def losses(model, renderer, batch):
    from minimal_vocoders.vocos import istft_same

    hidden, target, keep, voiced = batch
    mag, phase, delta = model(hidden)
    z = torch.polar(mag.clamp(max=np.log(100.)).exp(), phase)
    wave = istft_same(z.transpose(1, 2), SIZE, STEP, renderer.window)
    error = centered_mel(wave, renderer)-target
    level = (error.mean(-1)*keep).sum(1)/keep.sum(1).clamp_min(1)
    error = error-level[:, None, None]
    bands = error.unflatten(-1, (8, 10)).mean(-1)
    colour = bands-bands.mean(-1, keepdim=True)
    strong = keep & voiced
    tilt = colour[..., -2:].mean(-1)-colour[..., 2:5].mean(-1)

    def mean(x, mask):
        return (x*mask).sum()/mask.sum().clamp_min(1)

    return torch.stack([mean(error.abs().mean(-1), keep),
                        mean(colour.abs().mean(-1), strong),
                        mean(delta.square().mean(-1), keep),
                        mean(tilt, strong)])


def train(parent, cache, output, steps):
    state = torch.load(parent, map_location="cpu", weights_only=True)
    data = torch.load(cache, map_location="cpu", weights_only=True)
    if data["parent"] != digest(parent):
        raise ValueError("Expected the original text-clock parent")
    output.mkdir(parents=True)
    renderer = Waveform(state)
    train_rows, inner = [encode(renderer, rows) for rows in data["groups"]]
    validation = [pack(inner[i:i+4]) for i in range(0, len(inner), 4)]
    report = {}
    for adaptive in (False, True):
        for seed in (1071, 1072):
            name = f"{'adaptive' if adaptive else 'fixed'}-{seed}"
            model = Correction(renderer.decoder.out, adaptive).cuda()
            opt = torch.optim.AdamW(model.gain.parameters(), lr=.0002 if adaptive else .005)
            rng = np.random.default_rng(seed)
            best = float("inf")
            curve = {}
            start = time.monotonic()
            for step in range(steps+1):
                if step:
                    rows = [train_rows[i] for i in rng.integers(len(train_rows), size=4)]
                    opt.zero_grad(set_to_none=True)
                    mel, colour, drift, _ = losses(model, renderer, pack(rows))
                    (mel+.5*colour+.08*drift).backward()
                    opt.step()
                if step in (0, 50, 150, 300, steps):
                    with torch.no_grad():
                        score = torch.stack([losses(model, renderer, b) for b in validation]).mean(0)
                    curve[step] = score.tolist()
                    print(name, step, curve[step], flush=True)
                    cost = float(score[0]+.5*score[1])
                    if cost < best:
                        best, selected = cost, step
                        torch.save(dict(state, vocos_projection=model.merged()), output/f"{name}.pt")
            report[name] = dict(curve=curve, selected=selected, seconds=time.monotonic()-start)
    (output/"fit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("parent", "cache", "output"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--steps", type=int, default=600)
    args = cli.parse_args()
    torch.set_num_threads(1)
    train(**vars(args))
