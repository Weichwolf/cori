#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Export level-matched previews of subtle speech finishing from one fixed WAV."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
from scipy.io import wavfile

EQ = "equalizer=f=260:t=q:w=0.8:g=0.7,treble=f=5200:t=s:w=0.6:g=-1.25"
WARM = (EQ+",asplit=2[d][s];[s]asoftclip=type=tanh:threshold=0.28:oversample=4[w];"
        "[d][w]amix=inputs=2:weights='0.85 0.15':normalize=0")


def filtered(source, graph):
    cmd = ["ffmpeg", "-loglevel", "error", "-nostdin", "-i", str(source), "-af", graph,
           "-f", "f32le", "-c:a", "pcm_f32le", "pipe:1"]
    return np.frombuffer(subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout,
                         "<f4").astype(np.float64)


def export(source, output):
    sr, signal = wavfile.read(source)
    if signal.ndim != 1 or signal.dtype != np.int16 or not signal.any():
        raise ValueError("Expected mono PCM16 speech")
    dry = signal.astype(np.float64)/32768
    variants = dict(dry=dry, eq=filtered(source, EQ), saturation=filtered(source, WARM))
    if any(x.shape != dry.shape or not np.isfinite(x).all() for x in variants.values()):
        raise ValueError("Finishing changed length or produced bad samples")
    hop = round(.02*sr)
    power = np.pad(dry, (0, -len(dry)%hop)).reshape(-1, hop)
    active = (power**2).mean(1) > np.max((power**2).mean(1))*1e-3
    mask = active.repeat(hop)[:len(dry)]
    target = np.sqrt(np.mean(dry[mask]**2))
    for label, x in variants.items():
        gain = target/np.sqrt(np.mean(x[mask]**2))
        variants[label] = x*gain
        print(label, "matching gain dB", round(20*np.log10(gain), 3))
    peak = max(np.max(abs(x)) for x in variants.values())
    headroom = min(1., .88/peak)
    output.mkdir(parents=True)
    for label, x in variants.items():
        wavfile.write(output/(label+".wav"), sr, np.rint(x*headroom*32767).astype(np.int16))
    print("active RMS dBFS", round(20*np.log10(target*headroom), 3), "samples", len(dry))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    export(args.source, args.output)
