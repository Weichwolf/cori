#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure vowel periodicity on complete inventory clauses without validation recordings."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.cli import WORK
from inference.frontend.text import VOWELS
from training.corpus.splits import VALID
from training.corpus.control_data import check
from inference.models.vocoder import STEP, RATE


def periodicity(windows, rate):
    """Maximum normalized autocorrelation over plausible voice periods."""
    x = windows.float()-windows.float().mean(-1, keepdim=True)
    n = x.size(-1)
    width = 1 << (2*n-1).bit_length()
    lo, hi = round(rate/420), round(rate/85)+1
    corr = torch.fft.irfft(torch.fft.rfft(x, width).abs().square(), width)[..., lo:hi]
    energy = torch.nn.functional.pad(x.square().cumsum(-1), (1, 0))
    left = energy[..., n-hi+1:n-lo+1].flip(-1)
    right = energy[..., -1:]-energy[..., lo:hi]
    return (corr/(left*right).clamp_min(1e-16).sqrt()).amax(-1).clamp(0, 1)


def gather(work, vocab):
    units = json.loads((work/"clause-units.json").read_bytes())
    labels, mels, windows, rows = [], [], [], []
    for name, spans in sorted(units.items()):
        track = int(name.split("-")[0])
        check(dict(track=track, id=name, role="inventory"))
        if track in VALID:
            continue
        with np.load(work/"control-all"/(name+".npz")) as data:
            wave = data["x"]
            phones = data["labels"][data["idx"]]
            f0 = data["f0"]
        mel = np.load(work/"mel22"/(name+".npy"))
        step = STEP*100/RATE
        for a,b,_,_,words,mark,_ in spans:
            left,right = int(np.ceil(a/step)), min(len(mel), int(np.ceil(b/step)))
            selected = np.floor(np.arange(left,right)*step).astype(int).clip(a,b-1)
            mask = np.array([p[0] in VOWELS for p in phones[selected]])
            centres = selected[mask]*160+80
            centres = centres.clip(320, len(wave)-320)
            windows.append(wave[centres[:, None]+np.arange(-320,320)].astype(np.float32))
            labels.append(np.column_stack([[vocab[p] for p in phones[selected]], mask, f0[selected]]))
            mels.append(mel[left:right].astype(np.float16))
            rows.append((name, a, b, " ".join(words)+mark, len(selected)))
    result = torch.tensor(np.concatenate(labels), dtype=torch.float32)
    x = torch.from_numpy(np.concatenate(windows))
    strength = torch.zeros(len(result))
    strength[result[:,1].bool()] = torch.cat([periodicity(chunk.cuda(), 16000).cpu() for chunk in x.split(16384)])
    return rows, result, strength, torch.from_numpy(np.concatenate(mels))


def summary(rows, labels, strength):
    starts = np.cumsum([0]+[r[-1] for r in rows])
    for i, (name, a, b, text, _) in enumerate(rows):
        s = slice(starts[i], starts[i+1])
        mask = labels[s,1].bool()
        if mask.sum() < 12:
            continue
        yield (round(float(strength[s][mask].median()), 3),
               round(float((labels[s,2][mask] > 0).float().mean()), 3), i, name, a, b, text)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    vocab = torch.load(WORK/"paragraph/32/attention.pt", weights_only=True, map_location="cpu")["vocab"]
    data = gather(WORK/"dash-joins", vocab)
    print(len(data[0]), data[1].shape, data[3].shape)
    torch.save(data, args.output)
    values = sorted(summary(*data[:3]))
    print(len(values), np.percentile([r[0] for r in values], [0,1,5,25,50,75,95,99,100]))
    for row in values[:30]:
        print(row)
