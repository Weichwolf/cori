#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Time the complete text-to-PCM path, including first inference."""

import argparse
import io
import json
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter

START = perf_counter()
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inference.cli import read_lexicon, stream_audio
from inference.backends.reading_bundle import Bundle
from inference.backends.reading_graphs import installed
from inference.models.vocoder import RATE
import torch


def benchmark(args):
    if args.backend == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    bundle = Bundle(args.bundle)
    kind, state, graph = bundle.reader(args.backend)
    lexicon = read_lexicon(bundle.assets/"pronunciation.dict")
    times, length = [], 0
    with installed(graph, bundle.assets), torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        for _ in range(args.warm_runs+1):
            start = perf_counter()
            stream = stream_audio(io.BytesIO(args.text.encode()), lexicon, state, coreml=graph)
            current = sum(len(block) for block in stream)
            times.append(perf_counter()-start)
            if length and length != current:
                raise ValueError("Inconsistent PCM length")
            length = current
            if len(times) == 1:
                cold = perf_counter()-START
    seconds = length/(2*RATE)
    if seconds <= 0:
        raise ValueError("Expected spoken text")
    warm = statistics.median(times[1:])
    print(json.dumps(dict(backend=kind, cold_seconds=cold, first_inference_seconds=times[0],
                          warm_seconds=warm, audio_seconds=seconds, warm_real_time_factor=warm/seconds,
                          warm_runs=args.warm_runs), indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("text")
    cli.add_argument("--bundle", type=Path, default=ROOT/"local/coreml")
    cli.add_argument("--backend", choices=("auto", "cpu", "cuda", "coreml"), default="auto")
    cli.add_argument("--warm-runs", type=int, default=5)
    args = cli.parse_args()
    if args.warm_runs < 1:
        cli.error("Expected at least one warm run")
    benchmark(args)
