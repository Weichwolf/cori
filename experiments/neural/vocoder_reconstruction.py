#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure and learn bounded spectral compensation through a frozen vocoder."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.signal import resample_poly
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.paragraph_playback import records, WORK
from training.corpus.alignment_io import load_pcm
from experiments.neural.history_data import split
from experiments.neural.voice_colour import setup, analyse, metrics
from inference.models.reading_colour import Colour
from inference.models.vocoder import RATE, STEP, spectrum
from inference.playback.wav import write_pcm

STEPS = (0, 25, 75, 150)
SIZES = (256, 512, 1024)


def inventory():
    """Select complete passages, separating chapters before training."""
    panels = [[], []]
    for name, part, _, _ in records(WORK/"dash-joins", training=True, transitions=True):
        fold = split(name)
        frames = (part[-1][1]-part[0][0])*RATE/(100*STEP)
        if fold in (0, 1) and 90 <= frames <= 440:
            key = f"{name}-{part[0][0]}"
            panels[fold].append((key, name, part))
    return [sorted(rows, key=lambda r: hashlib.sha256(r[0].encode()).digest())[:limit]
            for rows, limit in zip(panels, (192, 48), strict=True)]


def load(panel):
    rows = []
    work = WORK/"dash-joins/four-books"
    inventory = {r["id"]: r for r in json.loads((work/"clips.json").read_bytes())}
    cache = {}
    for key, name, part in panel:
        split(name)
        r = inventory[name]
        track = r["track"]
        if track != int(name.split("-")[0]):
            raise ValueError("Wrong source track")
        source = load_pcm(work/"decoded", track, cache)
        origin = round(r["offset_seconds"]*44100)
        start, end = (origin+441*f for f in (part[0][0], part[-1][1]))
        wave = resample_poly(source[start:end].astype(np.float32)/32768, 1, 2)
        size = len(wave)//STEP
        wave = torch.tensor(wave[:size*STEP], device="cuda", dtype=torch.float32)
        rows.append((key, wave, spectrum(wave[None])[0, :size]))
    return rows


def batches(group, n, rng):
    for _ in range(n):
        size = min(3, len(group))
        yield [group[i] for i in rng.choice(len(group), size, replace=False)]


def batch(rows):
    lengths = torch.tensor([len(mel) for _, _, mel in rows], device="cuda")
    width = int(lengths.max())
    mels = torch.stack([torch.cat([m, m[-1:].expand(width-len(m), -1)]) for _, _, m in rows])
    signals = torch.stack([F.pad(w, (0, width*STEP-len(w))) for _, w, _ in rows])
    steps = torch.arange(width, device="cuda")
    mask = (steps >= 3) & (steps < lengths[:, None]-3)
    return mels, signals, mask


def spectral_distance(output, target, valid, windows):
    """Measure log-STFT discrepancy while omitting frequencies above 7.5 kHz."""
    losses = []
    for size, window in windows.items():
        hop = size//4
        def energy(w):
            return torch.stft(w.float(), size, hop, window=window, return_complex=True
                              ).abs()[:, :int(7500*size/RATE)+1, :-1]
        a, b = energy(output), energy(target)
        active = valid.repeat_interleave(STEP//hop, dim=1)
        error = (a.clamp_min(.003).log()-b.clamp_min(.003).log()).abs().mean(1)
        losses.append((error*active).sum(1)/active.sum(1).clamp_min(1))
    return torch.stack(losses).mean(0)


@torch.no_grad()
def check(net, engine, groups, windows):
    decoder, window, bands = engine
    scores = []
    for x, audio, mask in groups:
        wave = decoder(x if net is None else net(x))
        rec = analyse(wave, window, bands)
        scores.append(torch.stack([metrics(rec, x, mask)[:, 0],
                                   spectral_distance(wave, audio, mask, windows)], 1))
    return torch.cat(scores).mean(0)*8.68589


def fit(engine, train, held, windows, mode, seed):
    decoder, window, bands = engine
    torch.manual_seed(seed)
    net = Colour(64).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    best, history = None, []
    start = time.monotonic()
    for step, rows in enumerate(batches(train, STEPS[-1]+1, np.random.default_rng(seed))):
        if step in STEPS:
            score = check(net, engine, held, windows)
            history.append(score.cpu().tolist())
            criterion = float(score[0]+.4*score[1])
            if best is None or criterion < best[0]:
                best = (criterion, step, {k:v.cpu() for k,v in net.state_dict().items()})
        if step == STEPS[-1]:
            break
        x, audio, mask = batch(rows)
        z = net(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = decoder.synthesize(z)
        mag = metrics(analyse(out, window, bands), x, mask)[:, 0].mean()
        anchor = ((z-x).square().mean(-1)*mask).sum()/mask.sum()
        error = mag+.1*anchor
        if mode == "spectrum":
            error += .4*spectral_distance(out, audio, mask, windows).mean()
        opt.zero_grad(set_to_none=True)
        error.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    print(mode, seed, best[:2], np.array(history).round(3), round(time.monotonic()-start, 2),
          torch.cuda.max_memory_allocated()//2**20, flush=True)
    return best


@torch.no_grad()
def render_diagnostic(root, rows, engine, network, detail):
    decoder, window, bands = engine
    rows = sorted(rows, key=lambda r: hashlib.sha256(r[0].encode()).digest())
    variants = [("frozen", decoder, lambda x: x), ("detail", detail, lambda x:x),
                ("compensated", decoder, network)]
    stats = {k: [] for k, _, _ in variants}
    for i, (key, audio, x) in enumerate(rows):
        if i < 6:
            write_pcm(audio.cpu().numpy(), root/(key+"-original.wav"), RATE)
        x = x[None]
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        mask[:, :3] = mask[:, -3:] = False
        for label, dec, fn in variants:
            y = dec(fn(x))
            stats[label].append(metrics(analyse(y, window, bands), x, mask)[0].cpu().tolist())
            if i < 6:
                write_pcm(y[0].cpu().numpy(), root/(key+f"-{label}.wav"), RATE)
    print("reconstruction all", len(rows),
          {k:(np.array(v).mean(0)*8.68589).round(3).tolist() for k,v in stats.items()}, flush=True)
    (root/"reconstruction.json").write_text(json.dumps(stats, indent=2))


def run(root):
    root.mkdir()
    train, held = map(load, inventory())
    print("passages", len(train), len(held), "seconds", sum(len(w) for _, w, _ in train)/RATE, flush=True)
    engine = setup()
    decoder = engine[0]
    windows = {k:torch.hann_window(k, device="cuda") for k in SIZES}
    score_groups = [batch(held[i:i+3]) for i in range(0, len(held), 3)][:10]
    for mode in ("mel", "spectrum"):
        best = min((fit(engine, train, score_groups, windows, mode, seed) for seed in (801, 802)),
                   key=lambda row:row[0])
        net = Colour(64).cuda().eval()
        net.load_state_dict(best[2])
        state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
        folder = root/mode
        folder.mkdir()
        torch.save(dict(state, colour=best[2], colour_width=64), folder/"attention.pt")
        if mode == "spectrum":
            detail = torch.load(WORK/"voice-tail/detail344/attention.pt", weights_only=True,
                                map_location="cpu")["generator"]
            render_diagnostic(root, held, engine, net, decoder.adapted(detail))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    run(args.output)
