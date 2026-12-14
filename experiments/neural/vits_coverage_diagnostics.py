# SPDX-License-Identifier: GPL-3.0-only
"""Compare VITS posterior reconstruction and text prior on the same inventory clock."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path, PosixPath

import numpy as np
import torch

from experiments.neural.inflection_ceiling import track
from experiments.neural.vocoder_resolution import hnr
from inference.models.vocoder import RATE
from training.corpus.corpus_split import EXCLUDED
from training.corpus.splits import VALID

PER_BOOK = 4


def cases(data, previous):
    fresh = json.loads((data/"inventory.json").read_text())
    starting = json.loads((previous/"inventory.json").read_text())
    known = {row["id"] for row in starting["train"]}
    with (data/"train.csv").open(encoding="utf-8", newline="") as handle:
        table = list(csv.reader(handle, delimiter="|"))
    if fresh["sample_rate"] != RATE or len(table) != len(fresh["train"]):
        raise ValueError("Expected the prepared VITS inventory and matching training table")
    groups = {}
    for i, (entry, row) in enumerate(zip(fresh["train"], table, strict=True), 1):
        track, key, text = (entry[field] for field in ("track", "id", "text"))
        if track in EXCLUDED or track in VALID or row != [f"{key}.wav", text]:
            raise ValueError(f"Unexpected inventory sample {key}")
        if key not in known:
            groups.setdefault(track//100, []).append((i, entry))
    if set(groups) != {0, 1, 2, 3, 5, 7} or any(len(rows) < PER_BOOK for rows in groups.values()):
        raise ValueError("Expected new material in all six books")
    for book in sorted(groups):
        ranked = sorted(groups[book], key=lambda pair: sha256(f"vits-diagnose-v1:{pair[1]['id']}".encode()).digest())
        yield from ranked[:PER_BOOK]


def read_inputs(data, cache, row_number, entry):
    from piper_tts.train.vits.utils import get_cache_id

    path = data/"audio"/(entry["id"]+".wav")
    if sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"Inventory audio changed: {path}")
    cache_id = get_cache_id(row_number, entry["text"])
    if (cache/f"{cache_id}.txt").read_text() != entry["text"]:
        raise ValueError(f"Cache text differs for {path}")
    audio, spectrogram, ids = [
        torch.load(cache/f"{cache_id}.{suffix}.pt", map_location="cpu", weights_only=True)[None]
        for suffix in ("audio", "spec", "phonemes")
    ]
    if audio.size(-1) != entry["samples"] or ids.ndim != 2 or spectrogram.ndim != 3:
        raise ValueError(f"Unexpected cache tensor shape for {path}")
    return audio, spectrogram, ids


@torch.inference_mode()
def measure(model, audio, spectrogram, ids, seed):
    from piper_tts.train.vits.mel_processing import mel_spectrogram_torch

    net = model.model_g
    params = model.hparams
    if net.n_speakers != 1 or params.sample_rate != RATE:
        raise ValueError("Expected a single-speaker 22.05 kHz VITS generator")
    text_lengths = torch.tensor([ids.size(-1)])
    audio_lengths = torch.tensor([spectrogram.size(-1)])
    torch.manual_seed(seed)
    _, _, _, _, _, mask, (_, _, prior, _, posterior, _) = net(ids, text_lengths, spectrogram, audio_lengths)
    reconstructed = net.dec(posterior*mask)[0]
    aligned_prior = net.dec(net.flow(prior, mask, reverse=True)*mask)[0]
    read, _, _, _ = net.infer(ids, text_lengths, noise_scale=0., noise_scale_w=0.)

    length = min(audio.size(-1), reconstructed.size(-1), aligned_prior.size(-1))

    def mel(x):
        return mel_spectrogram_torch(x[:, :length], params.filter_length, params.mel_channels,
                                    RATE, params.hop_length, params.win_length, params.mel_fmin,
                                    params.mel_fmax)

    expected = mel(audio)
    errors = [(mel(x)-expected).abs().mean().item() for x in (reconstructed, aligned_prior)]
    # Compare the aligned paths on acoustic measurements at common times.
    signals = [x[0, :length].numpy() for x in (audio, reconstructed, aligned_prior)]
    positions = (np.arange(length*100//RATE)+.5)/100
    pitches = np.stack([track(x, RATE, positions, 485) for x in signals])
    voiced = (pitches > 0).all(0)
    pitch_error = abs(1200*np.log2(pitches[1:, voiced]/pitches[:1, voiced]))
    balance = np.stack([hnr(x, positions) for x in signals])
    strong = (balance[0] >= 10) & np.isfinite(balance).all(0)
    harmonic = abs(balance[1:, strong]-balance[:1, strong])
    return dict(posterior_mel=errors[0], aligned_prior_mel=errors[1],
                text_to_recorded_time=float(read.size(-1)/audio.size(-1)),
                voiced_points=int(voiced.sum()), strong_hnr_points=int(strong.sum()),
                pitch_cents=np.median(pitch_error, axis=1).tolist() if voiced.any() else None,
                hnr_db=np.median(harmonic, axis=1).tolist() if strong.any() else None)


def run(args):
    from piper_tts.train.vits.lightning import VitsModel

    inputs = [(entry, read_inputs(args.data, args.cache, i, entry)) for i, entry in cases(args.data, args.previous)]
    results = {}
    for label, path in args.model:
        with torch.serialization.safe_globals([PosixPath]):
            model = VitsModel.load_from_checkpoint(path, map_location="cpu", weights_only=True)
        model.eval()
        rows = [dict(id=entry["id"], track=entry["track"], **measure(model, *values, seed=418+i))
                for i, (entry, values) in enumerate(inputs)]
        results[label] = rows
        print(label, {key: round(sum(row[key] for row in rows)/len(rows), 5)
                      for key in ("posterior_mel", "aligned_prior_mel", "text_to_recorded_time")}, flush=True)
        for field in ("pitch_cents", "hnr_db"):
            values = [row[field] for row in rows if row[field] is not None]
            if values:
                print(label, field, len(values), "passage median", np.median(values, axis=0).round(3), flush=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--model", nargs=2, action="append", required=True, metavar=("LABEL", "CHECKPOINT"))
    args = cli.parse_args()
    if len({name for name, _ in args.model}) != len(args.model):
        cli.error("Expected distinct model labels")
    torch.set_num_threads(2)
    run(args)
