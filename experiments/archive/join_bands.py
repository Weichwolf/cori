#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare centre dips and changes at splices with both uncut inventory takes."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from experiments.archive.bank import RATE
from training.corpus.alignment_io import load_pcm
from experiments.archive.measure_joins import transitions
from experiments.archive.midi_speech import performance
from experiments.archive.phone_envelope import RESERVED
from experiments.archive.speech import PRELUDE, read_voice

WINDOW = np.hanning(512)
FREQ = np.fft.rfftfreq(len(WINDOW), 1/RATE)
EDGES = (80, 450, 1100, 2400, 4500, 8200)
BANDS = np.array([(FREQ >= a) & (FREQ < b) for a,b in zip(EDGES, EDGES[1:])])
OFFSETS = np.rint(np.arange(-2,3)*.005*RATE).astype(int)[:,None]+np.arange(-256,256)


def levels(pcm, frame):
    frames = pcm[frame+OFFSETS]*WINDOW
    power = abs(np.fft.rfft(frames)/(WINDOW.sum()*32768))**2
    return 10*np.log10(1e-10+power@BANDS.T)


def observations(corpus, bank, folder):
    cache = {}
    data = read_voice(bank)
    units = {u["file"]: u for u in data["units"]}
    files = sorted((folder/"midi").glob("*.mid")) or sorted(folder.glob("*.mid"))
    for path in files:
        score = performance(path, data, PRELUDE)
        stem = path.stem if "--" in path.stem else path.stem+"--python"
        rate, pcm = wavfile.read(folder/"clips"/(stem+".wav"))
        if rate != RATE or pcm.ndim != 1:
            raise ValueError("Expected full-rate mono audio")
        for frame, label, kind, left, right in transitions(score, units):
            if kind != "join" or min(frame, len(pcm)-frame) < .017*RATE:
                continue
            a,b = units[left],units[right]
            if a["track"] in RESERVED or b["track"] in RESERVED:
                raise ValueError("Invalid inventory source")
            if a["track"] == b["track"] and a["source_stop"] == b["source_start"]:
                continue
            original = []
            for unit, index in [(a,"source_stop"), (b,"source_start")]:
                take = load_pcm(corpus/"decoded", unit["track"], cache)
                if min(unit[index], len(take)-unit[index]) < .017*RATE:
                    break
                original.append(levels(take, unit[index]))
            if len(original) == 2:
                yield ("exit" if a.get("loop") else "entry" if b.get("loop") else "direct",
                       np.stack([levels(pcm, frame), *original]))


def report(rows):
    for name in ("direct", "entry", "exit"):
        values = [x for kind,x in rows if kind == name]
        if not values:
            continue
        stack = np.array(values)
        print(name, len(values))
        for source, data in [("recorded", stack[:,1:].reshape(-1,5,len(BANDS))),
                             ("rendered", stack[:,0])]:
            dip = data[:,2]-(data[:,0]+data[:,-1])/2
            step = np.abs(np.diff(data, axis=1)).max(axis=1)
            print(source, "median centre offset", np.median(dip,axis=0).round(2),
                  "median peak step", np.median(step,axis=0).round(2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus", "bank", "folder"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report(list(observations(args.corpus, args.bank, args.folder)))
