# SPDX-License-Identifier: GPL-3.0-only
"""Freeze Cori and Piper readings, then score both with the same forced aligner."""

import argparse
from hashlib import sha256
import io
import json
from math import isfinite
from pathlib import Path
import re
import shutil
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


def write_manifest(output, data, models):
    files = ["text.json", *(f"{name}/{key}.wav" for name in models for key in data)]
    manifest = {"models": models, "files": {file: digest(output/file) for file in files}}
    (output/"frozen.json").write_text(json.dumps(manifest, indent=2)+"\n")


def piper_audio(model, texts, output, length_scale=None):
    from piper_tts import PiperVoice, SynthesisConfig

    config = model.with_suffix(".onnx.json")
    voice = PiperVoice.load(model, config_path=config)
    if voice.config.sample_rate != RATE:
        raise ValueError("Expected a 22.05 kHz voice")
    if length_scale is None:
        length_scale = voice.config.length_scale
    if not isfinite(length_scale) or length_scale <= 0:
        raise ValueError("Expected a finite, positive length scale")
    settings = SynthesisConfig(noise_scale=0., noise_w_scale=0., sentence_silence=.4,
                               length_scale=length_scale)
    output.mkdir()
    for key, text in texts.items():
        with wave.open(str(output/(key+".wav")), "wb") as file:
            voice.synthesize_wav(text, file, syn_config=settings)
    return dict(weights=digest(model), config=digest(config), noise_scale=0.,
                noise_w_scale=0., sentence_silence=.4, length_scale=length_scale)


def freeze(output, data, baseline, candidates, lengths=None):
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
    models = {"cori": dict(weights=digest(baseline), vocoder="vocos")}
    lengths = lengths or {}
    for name, model in candidates.items():
        models[name] = piper_audio(model, texts, output/name, lengths.get(name))
    write_manifest(output, data, models)


def extend_frozen(output, data, previous, keep, candidates):
    """Carry verified text-only readings into a comparison with new models."""
    manifest = verify_frozen(previous, data)
    if (len(set(keep)) != len(keep) or not set(keep) <= manifest["models"].keys()
            or set(keep) & candidates.keys()):
        raise ValueError("Expected distinct prior and new model labels")
    output.mkdir(parents=True)
    paths = ["text.json", *(f"{name}/{key}.wav" for name in keep for key in data)]
    for name in keep:
        (output/name).mkdir()
    for path in paths:
        target = output/path
        shutil.copyfile(previous/path, target)
        if digest(target) != manifest["files"][path]:
            raise ValueError(f"Frozen file changed while copying: {path}")
    models = {name: manifest["models"][name] for name in keep}
    texts = {key: row[2] for key, row in data.items()}
    for name, model in candidates.items():
        models[name] = piper_audio(model, texts, output/name)
    write_manifest(output, data, models)


def pcm(path):
    rate, samples = wavfile.read(path)
    if rate != RATE or samples.ndim != 1 or samples.dtype != np.int16 or not len(samples):
        raise ValueError(f"Expected nonempty mono PCM16 on the vocoder clock in {path}")
    return samples


def write_alignment_wave(path, signal):
    upsampled = resample_poly(signal.astype(np.float32), 2, 1)
    wavfile.write(path, 2*RATE, np.rint(upsampled).clip(-32768, 32767).astype(np.int16))


def verify_frozen(frozen, data):
    manifest = json.loads((frozen/"frozen.json").read_bytes())
    names = list(manifest["models"])
    expected_files = {"text.json", *(f"{name}/{key}.wav" for name in names for key in data)}
    if set(manifest["files"]) != expected_files or any(
            digest(frozen/path) != expected for path, expected in manifest["files"].items()):
        raise ValueError("Frozen render is incomplete or changed")
    if json.loads((frozen/"text.json").read_bytes()) != {key: list(row) for key, row in data.items()}:
        raise ValueError("Frozen text differs from the development panel")
    return manifest


def alignment_input(output, frozen, reference, data):
    names = verify_frozen(frozen, data)["models"]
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
            write_alignment_wave(clips/f"{key}--{name}.wav", signal)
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
    cli.add_argument("--piper-length", nargs=2, action="append", default=[], metavar=("LABEL", "SCALE"))
    cli.add_argument("--aligned-reference", type=Path, required=True)
    args = cli.parse_args()
    candidates = {name: Path(model) for name, model in args.piper}
    if (len(candidates) != len(args.piper) or {"cori", "original"} & candidates.keys()
            or not all(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) for name in candidates)):
        cli.error("Expected distinct, simple model labels")
    try:
        lengths = {name: float(scale) for name, scale in args.piper_length}
    except ValueError:
        cli.error("Expected numeric Piper length scales")
    if (len(lengths) != len(args.piper_length) or not lengths.keys() <= candidates.keys()
            or any(not isfinite(scale) or scale <= 0 for scale in lengths.values())):
        cli.error("Expected a finite, positive length scale per selected Piper label")
    torch.set_num_threads(1)
    data = panel(args.book, args.edition, args.protocol)
    frozen = args.output/"frozen"
    freeze(frozen, data, args.baseline, candidates, lengths)
    aligned = args.output/"alignment-input"
    alignment_input(aligned, frozen, args.aligned_reference, data)
    realign([aligned], WORK/"hard20/pronunciation.dict", args.output/"aligned",
            WORK/"tooling/models/pretrained_models", {})
