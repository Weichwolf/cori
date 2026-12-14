#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure open-pipe neural playback and decoder block error on fresh English."""

import argparse
import io
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time
import wave

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from inference.cli import WORK, frame_inputs, load_network, read_lexicon, vocoder
from inference.models.reading_air import blend, texture
from inference.playback.reading_stream import sentences, blocks, RATE


def open_pipe(prompt, rest, path, *, engine="hifigan-quote-timing"):
    start = time.perf_counter()
    with subprocess.Popen([sys.executable, ROOT/'cori.py', engine, "--stream"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        try:
            process.stdin.write((prompt+"\n").encode())
            process.stdin.flush()
            ready, _, _ = select.select([process.stdout], [], [], 45)
            if not ready:
                raise RuntimeError("No response while stdin was open")
            first = process.stdout.read1(65536)
            if not first:
                raise RuntimeError("No audio before EOF")
            latency = time.perf_counter()-start
            more, _ = process.communicate(rest.encode(), timeout=120)
            if process.returncode:
                raise RuntimeError("Neural CLI failed")
        finally:
            if process.poll() is None:
                process.kill()
    data = first+more
    elapsed = time.perf_counter()-start
    if len(data)%2 or not np.any(np.frombuffer(data, "<i2")):
        raise ValueError("Expected non-silent PCM16")
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(data)
    return dict(start_to_first_s=latency, elapsed_s=elapsed, audio_s=len(data)/(2*RATE))


@torch.inference_mode()
def benchmark(cases):
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(WORK/"neural/hifigan-quote-timing.pt", map_location="cpu", weights_only=True)
    net = load_network(state).to(device)
    decoder = vocoder(device, state)
    lex = read_lexicon(WORK/"hard20/pronunciation.dict")
    measurements = []
    for key, text in cases:
        inside = False
        previous = None
        for sentence in sentences(io.BytesIO(text.encode()), tag_gaps=state.get("tag_gaps", False),
                                  paragraphs="paragraphs" in state,
                                  layout="layout" in state.get("paragraphs", {}),
                                  inverted="inverted" in state.get("relative", {})):
            start = time.perf_counter()
            x = frame_inputs(net, sentence, lex, state, streaming=True, inside=inside, previous=previous)
            if "paragraphs" in state:
                from inference.models.reading_paragraphs import previous_chunk
                previous = previous_chunk(sentence, x)
            x = x.to(device)
            gain = None
            if "relative" in state:
                from inference.models.reading_relative import envelope
                gain = envelope(sentence, x, state["relative"], inside)
            if "relative" in state or state.get("tag_gaps") or "dialogue" in state.get("prominence", {}):
                from inference.models.reading_dialogue import quoted
                _, inside = quoted(sentence, inside)
            mel = net(x, torch.ones(x.shape[:2], device=device, dtype=torch.bool))[0]
            layer = texture(net, sentence, x, mel)
            pieces = []
            for y in blocks(mel, decoder, layer=layer, gain=gain):
                pieces.append(y.cpu())
                if len(pieces) == 1:
                    first = time.perf_counter()-start
            elapsed = time.perf_counter()-start
            audio = torch.cat(pieces)
            full = blend(decoder(mel), layer).cpu()[0]
            if gain is not None:
                full = full*gain.cpu()
            peak = (audio-full).abs().max().item()*32000
            measurements.append(dict(case=key, seconds=len(audio)/RATE, first_ms=first*1000,
                                     elapsed_s=elapsed, peak_pcm_error=peak))
    return measurements


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prompts", type=Path, default=ROOT/"experiments/protocols/modern-english.json")
    args = parser.parse_args()
    os.environ["PATH"] = str(ROOT/"local/bin")+os.pathsep+os.environ.get("PATH", "")
    cases = json.loads(args.prompts.read_bytes())["cases"]
    args.output.mkdir()
    pipe = open_pipe(cases[0][1], "\n".join(t for k,t in cases[1:]), args.output/"readings.wav")
    print(pipe, flush=True)
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        rows = benchmark(cases)
    if round(pipe["audio_s"]*RATE) != sum(round(row["seconds"]*RATE) for row in rows):
        raise ValueError("Pipe and per-sentence sample counts differ")
    warm = rows[1:]
    print("sentences", len(rows), "warm median first ms", np.median([x["first_ms"] for x in warm]),
          "warm realtime factor", sum(x["elapsed_s"] for x in warm)/sum(x["seconds"] for x in warm),
          "peak PCM error", max(x["peak_pcm_error"] for x in rows))
    (args.output/"metrics.json").write_text(json.dumps(dict(pipe=pipe, rows=rows), indent=2))
