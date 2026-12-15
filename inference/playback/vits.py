# SPDX-License-Identifier: GPL-3.0-only
"""Sentence playback of the Piper VITS reader selected in the blind listening panel."""

import hashlib
import io
from pathlib import Path
import sys

from inference.models.vocoder import RATE
from inference.playback.reading_stream import sentences, write

LOCAL = Path(__file__).resolve().parents[2]/"local"
BASE = LOCAL/"vits-inventory-replication/onnx/full-1042.onnx"
HASHES = ("7f27248c01aaa813966fe390f609cbd32ac3c59486d56692795a140625a8f14d",
          "1d8d50dc3e58e7d66f774729db279f68d7fe13d4dc37a82785b87e683f4bdcbe")


def paths(folder):
    model = folder/"vits-piper.onnx" if folder else BASE
    return model, model.with_suffix(".onnx.json")


def audio(source, voice, settings):
    gap = bytes(2*int(RATE*settings.sentence_silence))
    started = False
    for text in sentences(source, tag_gaps=True, inverted=True):
        for chunk in voice.synthesize(text, settings):
            if started:
                yield gap
            yield chunk.audio_int16_bytes
            started = True


def play(args):
    model, config = paths(args.models)
    if not args.models:
        for path, expected in zip((model, config), HASHES, strict=True):
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Changed VITS asset at {path}")
    deps = LOCAL/"vits-piper/deps"
    if deps.is_dir():
        sys.path.insert(0, str(deps))
    from piper_tts import PiperVoice, SynthesisConfig
    voice = PiperVoice.load(model, config_path=config)
    if voice.config.sample_rate != RATE:
        raise ValueError("Expected 22050 Hz mono VITS output")
    settings = SynthesisConfig(noise_scale=0., noise_w_scale=0., length_scale=1.18, sentence_silence=.4)
    source = sys.stdin.buffer if args.stream else io.BytesIO(args.text.encode())
    write(audio(source, voice, settings), args.output, playback=not args.stream)
