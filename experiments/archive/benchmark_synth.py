#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare saved one-part MIDI against a resident CUDA oscillator and CPU replay."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.archive.bank import CHANNEL, RATE, sample_address, write_sample
from experiments.archive.gpu_synth import Oscillator
from experiments.archive.playback_contract import VERSION, playback_patch
from experiments.archive.intonation import mix_bent
from experiments.archive.midi_speech import performance
from experiments.archive.speech import direct_render, pcm_file, PRELUDE, to_midi


def probes(folder):
    """Exercise velocity layers, endpoint keys, phase wrapping and controller extrema."""
    bank = dict(bend_range=3, osc_detune=96, parallel_bp12=[116, 0], units=[])
    for i in range(24):
        selector, key, velocity = sample_address(i*120 + (119 if i == 23 else 0))
        x = np.zeros(2048, dtype="<i2")
        x[i:i+2] = [32767, -32768]
        unit = dict(selector=selector, key=key, velocity=velocity, frames=len(x), file=f"{i}.wav")
        bank["units"].append(unit)
        write_sample(folder/unit["file"], x.tobytes(), key)
    x = np.rint(20000*np.sin(2*np.pi*np.arange(2200)/210)).astype("<i2")
    bank["units"].append(dict(key=60, velocity=97, frames=len(x), file="held.wav",
                              selector=42, loop=[630, 1470]))
    write_sample(folder/"held.wav", x.tobytes(), 60)

    def note(key, velocity, at, end):
        return [(at, (0x90 | CHANNEL, key, velocity)), (end, (0x80 | CHANNEL, key, 0))]

    sweep = [event for i, u in enumerate(bank["units"][:-1])
             for event in note(u["key"], u["velocity"], i*2500, i*2500+2400)]
    held = note(60, 97, 0, 22050) + note(8, 97, 300, 3000)
    held += [(i*1500+500, (0xe0 | CHANNEL, v & 127, v >> 7))
             for i, v in enumerate((0, 1, 4096, 8192, 8193, 12288, 16382, 16383))]
    cc = [(i*2400, (0xb0 | CHANNEL, 2, v)) for i, v in enumerate((0, 127, 80, 20, 90))]
    bp = [(0, (0xb0 | CHANNEL, 53, 127)), (3000, (0xb0 | CHANNEL, 80, 100)),
          (9000, (0xb0 | CHANNEL, 81, 20)), (13000, (0xb0 | CHANNEL, 53, 0))]
    paths = []
    for i, messages in enumerate((sweep, held, held+cc, held+cc+bp, note(9, 1, 0, 2500))):
        path = folder / f"probe{i}.mid"
        to_midi(dict(messages=sorted(messages), frames=max(t for t, _ in messages)+500), path)
        if i == 4:
            try:
                performance(path, bank, PRELUDE)
            except ValueError as e:
                if "Unmapped MIDI note" not in str(e):
                    raise
            else:
                raise AssertionError("Invalid address accepted")
        else:
            paths.append(path)
    return bank, paths


def verify(directory, bank, paths, scratch, sizes):
    @lru_cache(maxsize=None)
    def load(file):
        return pcm_file(directory, file, raw=True)

    bank = playback_patch(bank)
    oscillator = Oscillator(bank, load)
    scores = [performance(path, bank, PRELUDE) for path in paths]
    expected = []
    for path, score in zip(paths, scores, strict=True):
        wave = scratch / "cpu.wav"
        direct_render(directory, score, wave, -1)
        first = wave.read_bytes()
        direct_render(directory, performance(path, bank, PRELUDE), wave, -1)
        if wave.read_bytes() != first:
            raise AssertionError(f"Unstable CPU replay of {path}")
        expected.append(mix_bent(score, load))

    for count in sizes:
        cases = scores[:count]
        start = perf_counter()
        reference = np.concatenate([mix_bent(s, load) for s in cases])
        cpu_ms = 1000*(perf_counter()-start)
        np.testing.assert_array_equal(reference, np.concatenate(expected[:count]))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        batch = oscillator.prepare(cases)
        torch.cuda.synchronize()
        setup_ms = 1000*(perf_counter()-start)
        actual = batch.render().cpu().numpy()
        np.testing.assert_array_equal(actual, reference)
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(20):
            batch.render()
        torch.cuda.synchronize()
        ms = 1000*(perf_counter()-start)/20
        print(json.dumps(dict(batch=count, frames=len(actual), cpu_ms=round(cpu_ms, 2),
                              setup_ms=round(setup_ms, 2), render_ms=round(ms, 3),
                              realtime=round(len(actual)/RATE*1000/ms),
                              peak_MiB=round(torch.cuda.max_memory_allocated()/2**20, 1),
                              cpu_filter=batch.filtering, max_pcm_error=0, spectral_error_db=0,
                              onset_drift_frames=0)))
        del batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("midi", type=Path, nargs="+")
    args = parser.parse_args()
    print(f"Contract {VERSION}", torch.cuda.get_device_name(), torch.__version__)
    with TemporaryDirectory(dir=ROOT/"local") as temp:
        scratch = Path(temp)
        bank, paths = probes(scratch)
        verify(scratch, bank, paths, scratch, [1, 2, 3, 4])
        bank = json.loads((args.bank/'bank.json').read_bytes())
        sizes = sorted({min(n, len(args.midi)) for n in (1, 4, len(args.midi))})
        verify(args.bank, bank, args.midi, scratch, sizes)


if __name__ == "__main__":
    main()
