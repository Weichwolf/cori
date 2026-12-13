#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure the source balance of the reader on matched training phone clocks."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.neural.phonation_data import WORK, RATE, STEP, VALID, check
from inference.cli import vocoder
from inference.models.reading_source import energies


def group(phone):
    from inference.frontend.text import VOWELS
    if phone[0] in VOWELS:
        return "vowel"
    if phone in ("s", "z", "ʃ", "ʒ", "tʃ", "dʒ"):
        return "sibilant"
    if phone in ("p", "b", "t", "d", "k", "ɡ", "ʔ"):
        return "stop"
    if phone in ("h", "f", "v", "θ", "ð", "ç"):
        return "fricative"
    return "silence" if phone == "#" else "sonorant"


def measure(wave, rate, centres):
    half = round(rate*.02)
    idx = centres.clamp(half, len(wave)-half)
    return energies(wave[idx[:,None]+torch.arange(-half, half, device=wave.device)], rate)


@torch.inference_mode()
def build(source, cache, work, state):
    rows, labels, _, _ = torch.load(source, weights_only=True, map_location="cpu")
    pred, pitch = torch.load(cache, weights_only=True, map_location="cpu")
    decoder = vocoder("cuda", state)
    spans = []
    offset = 0
    for name, a, b, _, n in rows:
        track = int(name.split("-")[0])
        check(dict(id=name, track=track, role="inventory"))
        if track in VALID:
            raise ValueError("Training only")
        byte = hashlib.sha256(name.encode()).digest()[0]
        if byte < 35 and n >= 16:
            spans.append((name, a, offset, n, byte < 7))
        offset += n
    if offset != len(pred):
        raise ValueError("Clock mismatch")
    print(len(spans), sum(r[3] for r in spans), flush=True)
    results = []
    for name,a,offset,n,held in spans:
        sl = slice(offset,offset+n)
        with np.load(work/"control-all"/(name+".npz")) as d:
            wave = torch.tensor(d["x"], device="cuda")
        first = int(np.ceil(a*RATE/(STEP*100)))
        centres = torch.arange(n, device="cuda")*STEP
        target = measure(wave, 16000, ((centres+first*STEP)*(16000/RATE)).round().long())
        audio = decoder(pred[sl].float().cuda()[None])[0]
        synth = measure(audio, RATE, centres)
        results.append((name, held, labels[sl,0].long(), pred[sl].clone(), pitch[sl].clone(),
                        *(v.cpu() for v in (*target,*synth))))
    return results


def summary(data, vocab):
    phones = {v:group(k) for k,v in vocab.items()}
    for split in (False, True):
        ids, _, _, target, conf, pred, prob = [torch.cat(v) for v in zip(*(r[2:] for r in data if r[1]==split))]
        for kind in ("vowel", "sonorant", "sibilant", "fricative", "stop"):
            mask = torch.tensor([phones[i]==kind for i in ids.tolist()])
            def stats(power, confidence):
                p = power[mask]
                share = p[...,0].sum(-1)/p.sum((-1,-2)).clamp_min(1e-12)
                tilt = p[...,3:,:].sum((-1,-2))/p.sum((-1,-2)).clamp_min(1e-12)
                return [round(float(v.median()),3) for v in (confidence[mask], share, tilt)]
            print(split,kind,int(mask.sum()), stats(target,conf),stats(pred,prob))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    state = torch.load(WORK/"paragraph/32/attention.pt", weights_only=True, map_location="cpu")
    data = build(args.source,args.cache,WORK/"dash-joins",state)
    torch.save(data,args.output)
    summary(data,state["vocab"])
