#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Render fresh prose from text only. Save reproducible diagnostics, never fit here."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from inference.cli import CHOICES, NEURAL, READERS, WORK, predict, read_lexicon
from inference.frontend.text import WORD, chunks
from inference.playback.wav import SR, write_pcm
from experiments.archive.control_synth import Synth


def novel(cases, corpus):
    def normalize(text):
        return " ".join(WORD.findall(chunks(text)))
    train = "\n".join(normalize(row["text"]) for row in json.loads(corpus.read_bytes()))
    for key, text in cases:
        if normalize(text) in train:
            raise ValueError(f"Inventory overlap in {key}")


def render(engine, folder, target, lexicon, cases, *, pitch_transfer=False, stream=False):
    raw = (folder/(engine+".pt")).read_bytes()
    state = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    if engine not in READERS and state["kind"] != engine:
        raise ValueError("Engine mismatch")
    report = dict(engine=engine, step=state["step"], sha256=hashlib.sha256(raw).hexdigest(),
                  parameters=sum(v.numel() for v in state["net"].values()), cases={})
    if "pitch_sources" in state:
        report["pitch_parameters"] = sum(v.numel() for source in state["pitch_sources"]
                                         for v in source["weights"].values())
    if stream:
        if pitch_transfer or state["kind"] != "reading":
            raise ValueError("Streaming requires a reader without pitch tracing")
        from inference.cli import stream_audio
        from inference.playback.reading_stream import write
        import wave
        report["stream"] = True
    if pitch_transfer:
        if state["kind"] != "reading":
            raise ValueError("Pitch transfer requires a neural acoustic model")
        from experiments.evaluation.reading_trials import transfer
        report["transfer"] = {}
    target.mkdir(parents=True)
    for key, text in cases:
        if stream:
            path = target/(key+".wav")
            write(stream_audio(io.BytesIO(text.encode()), lexicon, state), path)
            with wave.open(str(path)) as f:
                if not any(f.readframes(f.getnframes())):
                    raise ValueError("Empty streamed waveform")
                report["cases"][key] = dict(text=text, seconds=f.getnframes()/f.getframerate())
            continue
        trace = {} if pitch_transfer else None
        output = predict(text, lexicon, state, pitch_trace=trace)
        if pitch_transfer:
            report["transfer"][key] = transfer(output[0].numpy(), **trace)
        if engine in NEURAL or engine in READERS:
            audio = output[0].numpy()
        else:
            synth = Synth(engine, "cpu", state["tables"])
            audio = synth(output)[0].numpy()
            if not np.array_equal(audio, synth(output)[0].numpy()):
                raise ValueError("Unstable playback")
        if not np.isfinite(audio).all() or not np.any(audio):
            raise ValueError("Empty or nonfinite waveform")
        rate = 22050 if state["kind"] == "reading" else SR
        write_pcm(audio, target/(key+".wav"), rate)
        report["cases"][key] = dict(text=text, seconds=len(audio)/rate)
    if pitch_transfer:
        print("predicted/rendered P90-P10, correlation, error cents, shared fraction",
              np.median(list(report["transfer"].values()), axis=0).round(3))
    (target/"report.json").write_text(json.dumps(report, indent=2))
    print(engine, state["step"], len(cases), "new readings", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("engines", choices=CHOICES, nargs="+")
    cli.add_argument("--dictionary", type=Path, default=WORK/"hard20/pronunciation.dict")
    cli.add_argument("--models", type=Path)
    cli.add_argument("--prompts", type=Path, default=ROOT/"experiments/protocols/modern-english.json")
    cli.add_argument("--corpus", type=Path, default=WORK/"four-books/clips.json")
    cli.add_argument("--stream", action="store_true")
    cli.add_argument("--pitch-transfer", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    os.environ["PATH"] = str(ROOT/"local/bin")+os.pathsep+os.environ.get("PATH", "")
    cases = json.loads(args.prompts.read_bytes())["cases"]
    keys = [key for key, text in cases]
    if not keys or len(keys) != len(set(keys)) or not all(k.isidentifier() for k in keys):
        cli.error("Expected distinct prompt identifiers")
    novel(cases, args.corpus)
    lexicon = read_lexicon(args.dictionary)
    for kind in args.engines:
        models = args.models or WORK/("neural" if kind in NEURAL or kind in READERS else "lab")
        render(kind, models, args.output/kind, lexicon, cases, pitch_transfer=args.pitch_transfer,
               stream=args.stream)
