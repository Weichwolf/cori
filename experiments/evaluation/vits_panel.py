# SPDX-License-Identifier: GPL-3.0-only
"""Freeze Cori and Piper readings, then score both with the same forced aligner."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import wave

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch

from experiments.evaluation.willows_panel import panel
from inference.cli import WORK, read_lexicon, stream_audio
from inference.models.vocoder import RATE
from inference.playback.reading_stream import write
from training.corpus.alignment_io import read_tier
from training.corpus.prepare_willows import EDITIONS
from training.corpus.realign_book import realign


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def piper_audio(model, texts, output):
    from piper_tts import PiperVoice, SynthesisConfig

    config = model.with_suffix(".onnx.json")
    voice = PiperVoice.load(model, config_path=config)
    if voice.config.sample_rate != RATE:
        raise ValueError("Expected a 22.05 kHz voice")
    settings = SynthesisConfig(noise_scale=0., noise_w_scale=0., sentence_silence=.4)
    output.mkdir()
    for key, text in texts.items():
        with wave.open(str(output/(key+".wav")), "wb") as file:
            voice.synthesize_wav(text, file, syn_config=settings)
    return dict(weights=digest(model), config=digest(config), noise_scale=0.,
                noise_w_scale=0., sentence_silence=.4)


def freeze(output, data, baseline, candidates):
    texts = {key: row[2] for key, row in data.items()}
    output.mkdir(parents=True)
    (output/"text.json").write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")
    baseline_folder = output/"cori"
    baseline_folder.mkdir()
    state = torch.load(baseline, map_location="cpu", weights_only=True)
    state["vocoder"] = "vocos"
    lexicon = read_lexicon(WORK/"hard20/pronunciation.dict")
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        for key, text in texts.items():
            audio = stream_audio(io.BytesIO(text.encode()), lexicon, state)
            write(audio, baseline_folder/(key+".wav"))
    manifest = {"models": {"cori": dict(weights=digest(baseline), vocoder="vocos")}}
    for name, model in candidates.items():
        manifest["models"][name] = piper_audio(model, texts, output/name)
    files = ["text.json", *(f"{name}/{key}.wav" for name in manifest["models"] for key in data)]
    manifest["files"] = {file: digest(output/file) for file in files}
    (output/"frozen.json").write_text(json.dumps(manifest, indent=2)+"\n")


def pcm(path):
    rate, samples = wavfile.read(path)
    if rate != RATE or samples.ndim != 1 or samples.dtype != np.int16 or not len(samples):
        raise ValueError(f"Expected nonempty mono PCM16 on the vocoder clock in {path}")
    return samples


def alignment_input(output, frozen, reference, data):
    manifest = json.loads((frozen/"frozen.json").read_bytes())
    names = list(manifest["models"])
    expected_files = {"text.json", *(f"{name}/{key}.wav" for name in names for key in data)}
    if set(manifest["files"]) != expected_files or any(
            digest(frozen/path) != expected for path, expected in manifest["files"].items()):
        raise ValueError("Frozen render is incomplete or changed")
    if json.loads((frozen/"text.json").read_bytes()) != {key: list(row) for key, row in data.items()}:
        raise ValueError("Frozen text differs from the development panel")

    ranges = json.loads((reference/"reference-ranges.json").read_bytes())
    clips, labels = output/"clips", output/"synth/cori"
    clips.mkdir(parents=True)
    labels.mkdir(parents=True)
    for key, (_, _, _, expected) in data.items():
        grid = reference/"grids/cori"/(key+".TextGrid")
        if not grid.is_file():
            continue
        times = [(a, b, word) for a, b, word in read_tier(grid, "words") if word]
        context = ranges[key]
        if [word for _, _, word in times] != context["labels"]:
            continue
        first = context["start"]
        words = times[first:first+len(expected)]
        if [word for _, _, word in words] != expected:
            continue
        ref = pcm(reference/"clips/cori"/(key+".wav"))
        a, b = max(0, round((words[0][0]-.08)*RATE)), round((words[-1][1]+.08)*RATE)
        samples = {"original": ref[a:b], **{m: pcm(frozen/m/(key+".wav")) for m in names}}
        for name, signal in samples.items():
            upsampled = resample_poly(signal.astype(np.float32), 2, 1)
            wavfile.write(clips/f"{key}--{name}.wav", 2*RATE,
                          np.rint(upsampled).clip(-32768, 32767).astype(np.int16))
        (labels/(key+".lab")).write_text(" ".join(expected)+"\n")
    print("Prepared", len(list(labels.glob("*.lab"))), "paired passages for alignment", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("book", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--edition", choices=EDITIONS, required=True)
    cli.add_argument("--protocol", type=Path, required=True)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--piper", nargs=2, action="append", required=True, metavar=("LABEL", "ONNX"))
    cli.add_argument("--aligned-reference", type=Path, required=True)
    args = cli.parse_args()
    candidates = {name: Path(model) for name, model in args.piper}
    if (len(candidates) != len(args.piper) or {"cori", "original"} & candidates.keys()
            or not all(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) for name in candidates)):
        cli.error("Expected distinct, simple model labels")
    torch.set_num_threads(1)
    data = panel(args.book, args.edition, args.protocol)
    frozen = args.output/"frozen"
    freeze(frozen, data, args.baseline, candidates)
    aligned = args.output/"alignment-input"
    alignment_input(aligned, frozen, args.aligned_reference, data)
    realign([aligned], WORK/"hard20/pronunciation.dict", args.output/"aligned",
            WORK/"tooling/models/pretrained_models", {})
