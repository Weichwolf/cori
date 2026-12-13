#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Check batched CUDA one-shot interpolation against CPU replay of saved MIDI."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.archive.bank import CHANNEL, RATE
from experiments.archive.intonation import PHASE_BITS, ROW_BITS, TAPS, increment, mix_bent, phase_table
from experiments.archive.midi_speech import performance
from experiments.archive.speech import PRELUDE, to_midi


def read_cases(folder, count):
    bank = {"bend_range": 4, "units": [
        {"key": 60, "velocity": 64, "file": "noise", "frames": RATE}]}
    for index, bend in enumerate(np.linspace(0, 16383, count, dtype=int)):
        messages = [(0, (0x90 | CHANNEL, 60, 64)),
                    (256, (0xE0 | CHANNEL, bend & 127, bend >> 7)),
                    (RATE, (0x80 | CHANNEL, 60, 0))]
        path = folder / f"{index}.mid"
        to_midi({"frames": RATE, "messages": messages}, path)
        yield performance(path, bank, PRELUDE)


def render(source, coefficients, steps, times, switch):
    # One shared waveform and a separate MIDI pitch trajectory per row.
    phase = times.clamp(max=switch) * increment(0) + (times - switch).clamp(min=0) * steps
    return interpolate(source, coefficients, phase)


def interpolate(source, coefficients, phase):
    """Read padded shared PCM at batched nonnegative Q15 phase positions."""
    index = phase >> PHASE_BITS
    row = (phase >> (PHASE_BITS - ROW_BITS)) & ((1 << ROW_BITS) - 1)
    inside = index < len(source) - TAPS + 1
    index = index.clamp(max=len(source) - TAPS)
    total = torch.zeros_like(index)
    for tap in range(TAPS):
        total.addcmul_(source[index + tap], coefficients[row, tap])
    values = torch.round(total.double() / (1 << 21)).clamp(-32768, 32767)
    return torch.where(inside, values, 0).int()


def main():
    local = ROOT / "local"
    local.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=local) as folder:
        cases = list(read_cases(Path(folder), 64))
    samples = np.random.default_rng(2).integers(-32768, 32768, RATE, dtype=np.int16)
    start = perf_counter()
    expected = np.stack([mix_bent(case, lambda _: samples)[:RATE] for case in cases])
    cpu_ms = 1000 * (perf_counter() - start)
    changes = [case["wheel"][0] for case in cases]
    steps = [increment(bend * case["bend_range"] / 8192)
             for case, (_, bend) in zip(cases, changes, strict=True)]
    torch.cuda.reset_peak_memory_stats()
    args = (torch.tensor(np.pad(samples, (3, 4)), device="cuda", dtype=torch.int64),
            torch.tensor(phase_table(), device="cuda"),
            torch.tensor(steps, device="cuda")[:, None],
            torch.arange(RATE, device="cuda"),
            torch.tensor([t for t, _ in changes], device="cuda")[:, None])
    actual = render(*args).cpu().numpy()
    np.testing.assert_array_equal(actual, expected)
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(20):
        render(*args)
    stop.record()
    stop.synchronize()
    print(torch.cuda.get_device_name(), torch.__version__, "CUDA", torch.version.cuda)
    print(f"{actual.size} exact frames across {len(cases)} MIDI files. "
          f"CPU mix {cpu_ms:.2f} ms, resident GPU interpolation {start.elapsed_time(stop)/20:.2f} ms, "
          f"peak allocated {torch.cuda.max_memory_allocated()/2**20:.1f} MiB")


if __name__ == "__main__":
    main()
