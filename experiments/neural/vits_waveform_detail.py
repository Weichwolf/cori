# SPDX-License-Identifier: GPL-3.0-only
"""Inventory waveform targets for VITS on the learned duration clock."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from scipy.io import wavfile
import torch
from torch.nn import functional as F

from experiments.neural.spectral_clock import digest
from experiments.neural.vits_text_prior import padded, resample_targets
from inference.models.vocoder import RATE
from training.corpus.corpus_split import EXCLUDED
from training.corpus.splits import VALID

HOP = 256
ANCHOR = 512
MIN_LAG = 50
MAX_LAG = 276
STRONG_LOG_ODDS = 1.8
MIN_MEAN_SQUARE = .007**2


def autocorrelation(wave, minimum=MIN_LAG):
    """Return normalized correlation at each integer lag through MAX_LAG."""
    # Centre the overlap of the two compared windows approximately on the hop.
    width = ANCHOR+MAX_LAG
    edge = (width-HOP)//2
    windows = F.pad(wave, (edge, edge)).unfold(-1, width, HOP)
    anchor = windows[..., :ANCHOR]
    centered = anchor-anchor.mean(-1, keepdim=True)
    begin = slice(minimum, MAX_LAG+1)
    # For these positive lags the compared samples stay within each window.
    left = torch.fft.rfft(centered, n=1024)
    right = torch.fft.rfft(windows, n=1024)
    cross = torch.fft.irfft(left.conj()*right, n=1024)[..., begin]
    totals = F.pad(windows.cumsum(-1), (1, 0))
    squares = F.pad(windows.square().cumsum(-1), (1, 0))
    end = slice(minimum+ANCHOR, MAX_LAG+ANCHOR+1)
    other_energy = squares[..., end]-squares[..., begin]
    other_energy = other_energy-(totals[..., end]-totals[..., begin]).square()/ANCHOR
    anchor_energy = centered.square().sum(-1, keepdim=True)
    norm = (anchor_energy*other_energy.clamp_min(0.)).clamp_min(1e-10).sqrt()
    return cross/norm


def waveform_features(wave, correlation=None):
    """Measure pitch-independent periodicity, level and local peakiness per hop."""
    if correlation is None:
        correlation = autocorrelation(wave)
    peak = correlation.amax(dim=-1).clamp(.10, .985)

    padded = F.pad(wave, (1, 0))
    slope = (padded[..., 1:]-padded[..., :-1]).unfold(-1, HOP, HOP)
    floor = 1e-3
    crest = slope.abs().amax(-1).clamp_min(floor)/(slope.square().mean(-1)+floor**2).sqrt()
    level = wave.unfold(-1, HOP, HOP).square().mean(-1)
    return torch.stack((torch.logit(peak), level, crest.log()), dim=-1)


def frame_mean(values, selected):
    return ((values*selected).sum(-1)/selected.sum(-1).clamp_min(1)).mean()


def detail_errors(wave, valid, *, rows, correlation=None):
    prediction = waveform_features(wave, correlation)
    target, _ = padded([row["waveform_detail"] for row in rows])
    if target.shape != prediction.shape or target.shape[:2] != valid.shape:
        raise ValueError("Waveform detail and learned duration clocks differ")
    strong = valid & (target[..., 0] >= STRONG_LOG_ODDS) & (target[..., 1] >= MIN_MEAN_SQUARE)
    balance = F.smooth_l1_loss(prediction[..., 0], target[..., 0], reduction="none", beta=.5)
    peaks = (prediction[..., 2]-target[..., 2]-.12).clamp_min(0)

    return frame_mean(balance, strong), frame_mean(peaks, valid)


def inventory_audio(data, cache):
    if digest(data/"inventory.json") != cache["source"]:
        raise ValueError("The timing cache needs the original inventory")
    manifest = json.loads((data/"inventory.json").read_text())
    entries = {row["id"]: row for row in manifest["train"]}
    if len(entries) != len(manifest["train"]):
        raise ValueError("Duplicate waveform inventory identifier")
    return entries


def checked_audio(data, row, entry):
    path = data/"audio"/(row["id"]+".wav")
    if (entry["track"] != row["track"] or entry["track"] in EXCLUDED or
            entry["track"] in VALID or sha256(path.read_bytes()).hexdigest() != entry["sha256"]):
        raise ValueError(f"Unexpected waveform inventory entry {path}")
    rate, pcm = wavfile.read(path)
    count = len(row["aligned"])*HOP
    if (rate != RATE or pcm.dtype.name != "int16" or pcm.ndim != 1 or
            len(pcm) != entry["samples"] or not count <= len(pcm) < count+HOP):
        raise ValueError(f"Unexpected waveform clock for {path}")
    return pcm[:count]


@torch.no_grad()
def prepare(data, source, output):
    cache = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    entries = inventory_audio(data, cache)
    result = []
    for fold in cache["folds"]:
        features = {}
        strong, frames = 0, 0
        for row in fold:
            pcm = checked_audio(data, row, entries[row["id"]])
            wave = torch.from_numpy(pcm).cuda().float()/32768
            stats = waveform_features(wave).T
            bins = row["hidden"].size(0)
            original = row["aligned"].cuda().bincount(minlength=bins)
            predicted = row["text"].cuda().bincount(minlength=bins)
            mapped = resample_targets(stats, original, predicted).T
            features[row["id"]] = mapped.cpu().contiguous()
            strong += int(((mapped[:, 0] >= STRONG_LOG_ODDS) &
                           (mapped[:, 1] >= MIN_MEAN_SQUARE)).sum())
            frames += len(mapped)
        result.append(features)
        print(len(features), "passages;", strong, "strong frames of", frames, flush=True)
    torch.save(dict(source=digest(source), folds=result), output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("inventory", "clock_cache", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    prepare(args.inventory, args.clock_cache, args.output)
