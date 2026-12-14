# SPDX-License-Identifier: GPL-3.0-only
"""Make a shuffled, active-level matched comparison of Cori methods."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import secrets
import string
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from scipy.io import wavfile

from experiments.evaluation.listening_pairs import normalize_pcm
from inference.cli import ROOT, WORK
from inference.readers import SELECTED
from inference.models.vocoder import RATE


def compare(text, models, output, methods, seed):
    if not 2 <= len(methods) <= 26 or len(methods) != len(set(methods)):
        raise ValueError("Choose 2 to 26 distinct methods")
    paths = {name: models/f"{name}.pt" for name in methods}
    hashes = {name: sha256(p.read_bytes()).hexdigest() for name, p in paths.items()}
    order = random.Random(seed).sample(list(methods), len(methods))
    waves, key = [], {}
    with TemporaryDirectory(dir=ROOT/"local") as tmp:
        path = Path(tmp)/"sample.wav"
        for letter, name in zip(string.ascii_uppercase, order):
            start = time.monotonic()
            subprocess.run([sys.executable, ROOT/"cori.py", name, "--models", models, "--stream",
                            "-o", path], input=text.encode(), check=True, stdout=subprocess.DEVNULL)
            elapsed = time.monotonic()-start
            rate, x = wavfile.read(path)
            if rate != RATE:
                raise ValueError("Reader sample rate mismatch")
            waves.append(normalize_pcm(x, rate, path))
            key[letter] = dict(method=name, sha256=hashes[name], elapsed_s=elapsed, audio_s=len(x)/rate)
            path.unlink()
    scale = 30000/max(np.abs(w).max() for w in waves)
    output.mkdir(parents=True)
    sequence = []
    for letter, wave in zip(key, waves, strict=True):
        pcm = np.rint(wave*scale).astype(np.int16)
        wavfile.write(output/f"{letter}.wav", RATE, pcm)
        if sequence:
            sequence.append(np.zeros(RATE//2, dtype=np.int16))
        sequence.append(pcm)
    wavfile.write(output/"comparison.wav", RATE, np.concatenate(sequence))
    (output/"key.json").write_text(json.dumps(dict(text=text, seed=seed, readings=key), indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("text")
    cli.add_argument("output", type=Path)
    cli.add_argument("--models", type=Path, default=WORK/"neural")
    cli.add_argument("--methods", nargs="+", choices=tuple(SELECTED), default=list(SELECTED))
    cli.add_argument("--seed", type=int, default=secrets.randbits(64))
    compare(**vars(cli.parse_args()))
